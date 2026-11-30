"""Audio Event Analysis — этап 1 системы Universal Moment Detection.

Что делает: читает 16 кГц mono WAV (тот же, что уходит в Whisper), считает
спектральные/энергетические ряды, превращает их в события с абсолютными
таймкодами и собирает из событий клип-кандидаты с абсолютной оценкой 0…100.

Чего НЕ делает: не классифицирует звуки (смех/крик/музыка), не понимает смысл,
не трогает Whisper, UI и рендер. Всё, что здесь есть, — Tier A: детекторы
изменений. Поэтому слаг вида ``music_like_*`` помечен как эвристика и сам по
себе клип не создаёт.

Соглашения по времени:
* все внешние таймкоды — абсолютные секунды исходного видео;
* ``analyzed_from`` в сигналах — это смещение WAV относительно источника
  (для ручного интервала ``extract_start``), поэтому локальное время кадра
  складывается с ним при выпуске событий и кандидатов.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime

import numpy as np
import scipy.io.wavfile as wavfile
from scipy.ndimage import uniform_filter1d, median_filter
from scipy.signal import find_peaks

SCHEMA = 2

SAMPLE_RATE = 16000
FRAME_SIZE = 1024
HOP = 512
FRAME_RATE = SAMPLE_RATE / HOP          # 31.25 кадров в секунду
BAND_DECIMATION = 4                     # полосы/центроид: 7.8125 Гц
LOW_CUT_HZ = 40.0                       # ниже — гул и DC, не считаем
BLOCK_SECONDS = 60.0                    # блочная обработка: RAM не растёт с длиной

# ─── Стартовые пороги. НЕ откалиброваны: значения для первого прогона ────────
ONSET_MIN_RELATIVE = 0.10               # доля спектра, появившаяся за кадр
ONSET_RELATIVE_SPAN = 0.45              # 0.10 → 0.0, 0.55 → 1.0
ONSET_RISE_DB = 4.0                     # атака: кадр громче предыдущего на 4 дБ
ONSET_RATIO_MIN = 2.5                   # и минимум 2.5× локального среднего потока
ONSET_MIN_GAP = 0.25                    # секунд между онсетами
ENERGY_JUMP_DB = 8.0                    # ступень громкости
ENERGY_AFTER = 0.3                      # окно «после»
ENERGY_BASELINE = 1.5                   # окно «до»
ENERGY_JUMP_SPAN = 18.0                 # 18 дБ → сила 1.0
ENERGY_BASELINE_STABILITY_DB = 6.0      # база должна быть ровной, иначе это не «ступень»
SILENCE_DBFS = -45.0                    # абсолютный порог тишины
SILENCE_RELATIVE = 25.0                 # и не громче «громкий уровень − 25 дБ»
SILENCE_MIN_SECONDS = 0.4
SILENCE_BREAK_MIN_SECONDS = 1.0         # разрыв тишины считаем только после настоящей паузы
BAND_SHIFT_DISTANCE = 0.28              # косинусное расстояние между полосами
BAND_SHIFT_SPAN = 0.5
BAND_SHIFT_MIN_GAP = 1.0
BAND_SHIFT_ENERGY_RATIO = 0.4           # смена тембра при похожей громкости, не всплеск
MUSIC_WINDOW = 4.0                      # окно периодичности онсетов
MUSIC_MIN_ONSETS = 6
MUSIC_REGULARITY = 0.20                 # CV интервалов ниже — «ритмично»
MUSIC_STOP_QUIET = 2.0

EVENT_MIN_STRENGTH = 0.35               # ниже — событие не участвует в клипах
CANDIDATE_FLOOR = 45                    # абсолютный минимум качества клипа
CLUSTER_GAP = 3.0                       # события ближе — один «момент»
CLUSTER_MAX_SPAN = 12.0                 # но не растягиваем момент бесконечно
PERIODIC_CLUSTER = 0.75                 # регулярность, после которой кластер «просто ритм»
TAIL_SECONDS = 0.6                      # тот же мягкий хвост, что в рендере
NMS_OVERLAP = 0.4                       # доля пересечения для склейки дублей
SNAP_WINDOW = 1.5                       # притягивание старта к тишине/провалу

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")

TIER_SIGNAL = "signal"
TIER_HEURISTIC = "heuristic"


# ─── Кеш ────────────────────────────────────────────────────────────────────

def signal_tag() -> str:
    """Хеш параметров анализа: меняем порог или шаг → старый кеш не используется."""
    payload = json.dumps({
        "schema": SCHEMA,
        "sample_rate": SAMPLE_RATE,
        "frame": FRAME_SIZE,
        "hop": HOP,
        "low_cut": LOW_CUT_HZ,
        "band_dec": BAND_DECIMATION,
        "onset": [ONSET_MIN_RELATIVE, ONSET_RISE_DB, ONSET_RATIO_MIN],
        "silence": [SILENCE_DBFS, SILENCE_RELATIVE],
        "band_shift": BAND_SHIFT_DISTANCE,
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def cache_paths(fingerprint: str, span: str, cache_dir: str = None):
    folder = cache_dir or CACHE_DIR
    base = "sig_%s_%s_%s" % (signal_tag(), fingerprint, span or "full")
    return os.path.join(folder, base + ".npz"), os.path.join(folder, base + ".json")


def save_audio_signals(signals: dict, fingerprint: str, span: str, cache_dir: str = None) -> None:
    """Пишет тяжёлые ряды в .npz, метаданные и события-заготовки в .json."""
    if not fingerprint:
        return
    npz_path, json_path = cache_paths(fingerprint, span, cache_dir)
    try:
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)
        tmp_npz = npz_path + ".tmp.npz"
        np.savez_compressed(
            tmp_npz,
            rms_db=signals["rms_db"],
            flux=signals["flux"],
            flux_z=signals["flux_z"],
            flux_rel=signals["flux_rel"],
            mag_total=signals["mag_total"],
            bands=signals["bands"],
            centroid_hz=signals["centroid_hz"],
        )
        os.replace(tmp_npz, npz_path)

        payload = {
            "schema": SCHEMA,
            "tag": signal_tag(),
            "created": datetime.now().isoformat(timespec="seconds"),
            "analyzed_from": float(signals["analyzed_from"]),
            "duration": float(signals["duration"]),
            "frame_rate": float(signals["frame_rate"]),
            "band_rate": float(signals["band_rate"]),
            "silence": signals["silence"],
            "onsets": signals["onsets"],
            "stats": signals["stats"],
        }
        tmp_json = json_path + ".tmp"
        with open(tmp_json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        os.replace(tmp_json, json_path)
    except Exception:
        return


def load_audio_signals(fingerprint: str, span: str, cache_dir: str = None):
    """Возвращает сигналы из кеша или None. Повреждённый/чужой кеш — это промах."""
    if not fingerprint:
        return None
    npz_path, json_path = cache_paths(fingerprint, span, cache_dir)
    if not (os.path.isfile(npz_path) and os.path.isfile(json_path)):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if meta.get("schema") != SCHEMA or meta.get("tag") != signal_tag():
            return None
        with np.load(npz_path) as arrays:
            rms_db = np.asarray(arrays["rms_db"], dtype=np.float32)
            flux = np.asarray(arrays["flux"], dtype=np.float32)
            flux_z = np.asarray(arrays["flux_z"], dtype=np.float32)
            flux_rel = np.asarray(arrays["flux_rel"], dtype=np.float32)
            mag_total = np.asarray(arrays["mag_total"], dtype=np.float32)
            bands = np.asarray(arrays["bands"], dtype=np.float32)
            centroid = np.asarray(arrays["centroid_hz"], dtype=np.float32)
        if rms_db.size != flux.size or flux.size != flux_z.size or flux_rel.size != flux.size:
            return None
        signals = {
            "schema": SCHEMA,
            "analyzed_from": float(meta["analyzed_from"]),
            "duration": float(meta["duration"]),
            "frame_rate": float(meta["frame_rate"]),
            "band_rate": float(meta["band_rate"]),
            "rms_db": rms_db,
            "flux": flux,
            "flux_z": flux_z,
            "flux_rel": flux_rel,
            "mag_total": mag_total,
            "bands": bands,
            "centroid_hz": centroid,
            "silence": [list(pair) for pair in meta.get("silence") or []],
            "onsets": [[float(t), float(s)] for t, s in meta.get("onsets") or []],
            "stats": meta.get("stats") or {},
        }
        return signals
    except Exception:
        return None


# ─── Анализ сигналов ────────────────────────────────────────────────────────

def _to_float32(segment: np.ndarray, dtype) -> np.ndarray:
    data = np.asarray(segment)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if dtype == np.int16:
        return data / 32768.0
    if dtype == np.int32:
        return data / 2147483648.0
    if dtype == np.uint8:
        return (data - 128.0) / 128.0
    return data


def _empty_signals(analyzed_from: float, duration: float) -> dict:
    return {
        "schema": SCHEMA,
        "analyzed_from": float(analyzed_from),
        "duration": float(duration),
        "frame_rate": float(FRAME_RATE),
        "band_rate": float(FRAME_RATE / BAND_DECIMATION),
        "rms_db": np.zeros(0, dtype=np.float32),
        "flux": np.zeros(0, dtype=np.float32),
        "flux_z": np.zeros(0, dtype=np.float32),
        "flux_rel": np.zeros(0, dtype=np.float32),
        "mag_total": np.zeros(0, dtype=np.float32),
        "bands": np.zeros((0, 4), dtype=np.float32),
        "centroid_hz": np.zeros(0, dtype=np.float32),
        "silence": [],
        "onsets": [],
        "stats": {"frames": 0},
    }


def analyze_audio_signals(wav_path: str, start: float = 0.0, duration: float = None,
                          block_seconds: float = BLOCK_SECONDS) -> dict:
    """Считает сигналы блоками по 60 с: пик RAM не зависит от длины ролика.

    ``start`` — смещение WAV относительно источника (ручной интервал): все
    выпускаемые таймкоды будут абсолютными.
    """
    rate, raw = wavfile.read(wav_path, mmap=True)
    total_samples = raw.shape[0]
    if duration is not None and duration > 0:
        total_samples = min(total_samples, int(round(duration * rate)))
    if total_samples < FRAME_SIZE:
        return _empty_signals(start, (duration or total_samples / float(rate or 1)))

    n_frames = 1 + (total_samples - FRAME_SIZE) // HOP
    rms_db = np.zeros(n_frames, dtype=np.float32)
    flux = np.zeros(n_frames, dtype=np.float32)
    mag_total = np.zeros(n_frames, dtype=np.float32)
    bands = np.zeros((n_frames, 4), dtype=np.float32)
    centroid = np.zeros(n_frames, dtype=np.float32)

    window = np.hanning(FRAME_SIZE).astype(np.float32)
    freqs = np.fft.rfftfreq(FRAME_SIZE, 1.0 / rate).astype(np.float32)
    low_bin = max(1, int(np.searchsorted(freqs, LOW_CUT_HZ)))
    edges = [low_bin,
             int(np.searchsorted(freqs, 200.0)),
             int(np.searchsorted(freqs, 800.0)),
             int(np.searchsorted(freqs, 2500.0)),
             len(freqs)]

    frames_per_block = max(1, int(block_seconds * rate) // HOP)
    prev_mag = None
    frame_index = 0
    while frame_index < n_frames:
        count = min(frames_per_block, n_frames - frame_index)
        first = frame_index * HOP
        last = first + (count - 1) * HOP + FRAME_SIZE
        segment = _to_float32(raw[first:last], raw.dtype)
        frames = np.lib.stride_tricks.sliding_window_view(segment, FRAME_SIZE)[::HOP][:count]
        frames = np.ascontiguousarray(frames)

        rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9
        rms_db[frame_index:frame_index + count] = 20.0 * np.log10(rms)

        mag = np.abs(np.fft.rfft(frames * window, axis=1)).astype(np.float32)
        mag[:, :low_bin] = 0.0

        for band in range(4):
            bands[frame_index:frame_index + count, band] = \
                mag[:, edges[band]:edges[band + 1]].sum(axis=1)

        total_mag = mag.sum(axis=1) + 1e-9
        mag_total[frame_index:frame_index + count] = total_mag
        centroid[frame_index:frame_index + count] = (mag * freqs).sum(axis=1) / total_mag

        if prev_mag is None:
            if count > 1:
                diff = np.diff(mag, axis=0)
                flux[frame_index + 1:frame_index + count] = np.maximum(diff, 0.0).sum(axis=1)
        else:
            stacked = np.vstack([prev_mag, mag])
            diff = np.diff(stacked, axis=0)
            flux[frame_index:frame_index + count] = np.maximum(diff, 0.0).sum(axis=1)

        prev_mag = mag[-1:].copy()
        frame_index += count

    median_flux = float(np.median(flux)) if flux.size else 0.0
    mad = float(np.median(np.abs(flux - median_flux))) if flux.size else 0.0
    scale = 1.4826 * mad + 1e-6
    flux_z = ((flux - median_flux) / scale).astype(np.float32)
    # физическая доля спектра, появившаяся за кадр: не зависит от громкости файла
    flux_rel = (flux / (mag_total + 1e-9)).astype(np.float32)

    band_frames = n_frames // BAND_DECIMATION
    if band_frames:
        bands_dec = bands[:band_frames * BAND_DECIMATION].reshape(band_frames, BAND_DECIMATION, 4).mean(axis=1)
        centroid_dec = centroid[:band_frames * BAND_DECIMATION].reshape(band_frames, BAND_DECIMATION).mean(axis=1)
    else:
        bands_dec = np.zeros((0, 4), dtype=np.float32)
        centroid_dec = np.zeros(0, dtype=np.float32)

    signals = {
        "schema": SCHEMA,
        "analyzed_from": float(start),
        "duration": float(total_samples / float(rate)),
        "frame_rate": float(FRAME_RATE),
        "band_rate": float(FRAME_RATE / BAND_DECIMATION),
        "rms_db": rms_db,
        "flux": flux,
        "flux_z": flux_z,
        "flux_rel": flux_rel,
        "mag_total": mag_total,
        "bands": bands_dec.astype(np.float32),
        "centroid_hz": centroid_dec.astype(np.float32),
        "silence": [],
        "onsets": [],
        "stats": {
            "frames": int(n_frames),
            "flux_median": median_flux,
            "flux_mad": mad,
            "rms_median": float(np.median(rms_db)),
        },
    }
    signals["silence"] = _detect_silence(signals)
    signals["onsets"] = _detect_onsets(signals)
    return signals


def _silence_threshold(rms_db: np.ndarray) -> float:
    """Тишина: не громче абсолютного потолка и на 25 дБ ниже громкой части ролика.

    Опираться на медиану нельзя: если в ролике больше половины тишины, медиана
    уезжает в −180 дБ и тишина перестаёт детектироваться вообще.
    """
    if not rms_db.size:
        return SILENCE_DBFS
    loud_level = float(np.percentile(rms_db, 90))
    return min(SILENCE_DBFS, loud_level - SILENCE_RELATIVE)


def _detect_silence(signals: dict):
    """Интервалы тишины в абсолютных секундах (нужны для привязки границ)."""
    rms_db = signals["rms_db"]
    if rms_db.size == 0:
        return []
    threshold = _silence_threshold(rms_db)
    quiet = rms_db < threshold
    min_frames = max(1, int(SILENCE_MIN_SECONDS * signals["frame_rate"]))
    intervals = []
    start_idx = None
    for index, flag in enumerate(quiet):
        if flag and start_idx is None:
            start_idx = index
        elif not flag and start_idx is not None:
            if index - start_idx >= min_frames:
                intervals.append([_frame_time(signals, start_idx), _frame_time(signals, index)])
            start_idx = None
    if start_idx is not None and len(quiet) - start_idx >= min_frames:
        intervals.append([_frame_time(signals, start_idx), _frame_time(signals, len(quiet) - 1)])
    return intervals


def _detect_onsets(signals: dict):
    """Атаки: кадр, где одновременно выросла энергия и появилась новая часть спектра.

    Все три условия — физические: z-нормировка не используется, потому что на
    тишине MAD равен нулю и z разлетается в миллионы (любой шорох «проходит»).
    """
    flux = signals["flux"]
    flux_rel = signals["flux_rel"]
    mag_total = signals["mag_total"]
    rms_db = signals["rms_db"]
    if flux.size < 3:
        return []
    window = max(3, int(4.0 * signals["frame_rate"]))
    local_mean = uniform_filter1d(flux.astype(np.float64), size=window, mode="nearest")
    ratio = flux / np.maximum(local_mean, 1e-6)

    previous = np.concatenate(([rms_db[0]], rms_db[:-1]))
    rise_db = rms_db - previous
    threshold = _silence_threshold(rms_db) + 6.0

    # пик потока и пик громкости часто попадают в соседние кадры (окно 50 % перекрытия),
    # поэтому атаку проверяем по окну ±1 кадр, иначе половина ударов теряется
    left = np.maximum(np.arange(flux.size) - 1, 0)
    right = np.minimum(np.arange(flux.size) + 1, flux.size - 1)
    rise_window = np.maximum(np.maximum(rise_db[left], rise_db), rise_db[right])
    rel_window = np.maximum(np.maximum(flux_rel[left], flux_rel), flux_rel[right])

    peaks, _ = find_peaks(flux, distance=max(1, int(ONSET_MIN_GAP * signals["frame_rate"])))
    onsets = []
    for index in peaks:
        if rise_window[index] < ONSET_RISE_DB:   # не атака: например, резкий конец звука
            continue
        if rel_window[index] < ONSET_MIN_RELATIVE:
            continue
        if ratio[index] < ONSET_RATIO_MIN:
            continue
        if rms_db[index] < threshold:
            continue
        strength = float(np.clip((rel_window[index] - ONSET_MIN_RELATIVE) / ONSET_RELATIVE_SPAN,
                                 0.0, 1.0))
        onsets.append([_frame_time(signals, index), strength])
    return onsets


def _frame_time(signals: dict, index: float) -> float:
    return float(signals["analyzed_from"]) + float(index) / float(signals["frame_rate"])


def _slice(signals: dict, t0: float, t1: float) -> np.ndarray:
    rate = signals["frame_rate"]
    base = signals["analyzed_from"]
    start = int(max(0, round((t0 - base) * rate)))
    end = int(min(signals["rms_db"].size, round((t1 - base) * rate)))
    return signals["rms_db"][start:end]


# ─── События ────────────────────────────────────────────────────────────────

def detect_audio_events(signals: dict):
    """Ряды → события с абсолютным временем. Никакой семантики, только изменения."""
    events = []
    frame_rate = signals["frame_rate"]
    duration = signals["duration"]

    for t, strength in signals["onsets"]:
        if t > signals["analyzed_from"] + duration:
            continue
        events.append({
            "kind": "loud_onset",
            "t0": t,
            "t1": t,
            "strength": float(strength),
            "source": "audio",
            "tier": TIER_SIGNAL,
            "meta": {},
        })

    rms_db = signals["rms_db"]
    after = max(1, int(ENERGY_AFTER * frame_rate))
    baseline = max(1, int(ENERGY_BASELINE * frame_rate))
    if rms_db.size > after + baseline:
        quiet_threshold = _silence_threshold(rms_db)
        cooldown = int(1.5 * frame_rate)
        # скользящие средние через cumsum: O(1) на кадр вместо срезов и mean
        cumulative = np.concatenate(([0.0], np.cumsum(rms_db, dtype=np.float64)))
        idx = np.arange(baseline, rms_db.size - after)
        mean_before = (cumulative[idx] - cumulative[idx - baseline]) / baseline
        mean_after = (cumulative[idx + after] - cumulative[idx]) / after
        delta_array = mean_after - mean_before
        hot = idx[(delta_array >= ENERGY_JUMP_DB) & (mean_after >= quiet_threshold)]

        last_index = -cooldown
        for index in hot:
            if index - last_index < cooldown:
                continue
            window_before = rms_db[index - baseline:index]
            spread = float(np.percentile(window_before, 95) - np.percentile(window_before, 5))
            if spread > ENERGY_BASELINE_STABILITY_DB:
                continue        # база не ровная: это хвост предыдущего события, а не ступень
            last_index = index
            delta = float(delta_array[index - baseline])
            events.append({
                "kind": "energy_jump",
                "t0": _frame_time(signals, index),
                "t1": _frame_time(signals, index + after),
                "strength": float(np.clip(delta / ENERGY_JUMP_SPAN, 0.0, 1.0)),
                "source": "audio",
                "tier": TIER_SIGNAL,
                "meta": {"db_delta": round(delta, 1)},
            })

    for start_t, end_t in signals["silence"]:
        if end_t - start_t < SILENCE_BREAK_MIN_SECONDS:
            continue        # короткие провалы (паузы между ударами) — не разрыв
        after_slice = _slice(signals, end_t, min(end_t + 0.3, signals["analyzed_from"] + duration))
        before_slice = _slice(signals, start_t, end_t)
        if after_slice.size == 0 or before_slice.size == 0:
            continue
        rise = float(np.mean(after_slice) - np.mean(before_slice))
        if rise < ENERGY_JUMP_DB:
            continue
        events.append({
            "kind": "silence_break",
            "t0": end_t,
            "t1": min(end_t + 0.3, signals["analyzed_from"] + duration),
            "strength": float(np.clip(rise / ENERGY_JUMP_SPAN, 0.0, 1.0)),
            "source": "audio",
            "tier": TIER_SIGNAL,
            "meta": {"db_delta": round(rise, 1)},
        })

    events.extend(_detect_band_shifts(signals))
    events.extend(_detect_music_like(signals))

    events.sort(key=lambda event: event["t0"])
    return events


def _detect_band_shifts(signals: dict):
    """Смена «окраски» звука: косинусное расстояние между векторами полос."""
    bands = signals["bands"]
    if bands.shape[0] < 4:
        return []
    rate = signals["band_rate"]
    half = max(1, int(0.4 * rate))
    gap = max(1, int(0.1 * rate))
    if bands.shape[0] < 2 * (half + gap) + 2:
        return []

    cumulative = np.concatenate((np.zeros((1, 4), dtype=np.float64), np.cumsum(bands, axis=0)), axis=0)
    idx = np.arange(half + gap, bands.shape[0] - half - gap)
    before = (cumulative[idx - gap] - cumulative[idx - half - gap]) / float(half)
    after = (cumulative[idx + half + gap] - cumulative[idx + gap]) / float(half)
    dot = (before * after).sum(axis=1)
    norms = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    distances = 1.0 - dot / np.maximum(norms, 1e-12)

    energies = bands.sum(axis=1)
    floor = float(np.median(energies)) * 0.2 if energies.size else 0.0

    # смена тембра должна быть устойчивой и при похожей громкости:
    # короткий удар меняет полосы, но это не «смена сцены»
    energy_before = before.sum(axis=1)
    energy_after = after.sum(axis=1)
    loudness_ratio = np.minimum(energy_before, energy_after) / np.maximum(
        np.maximum(energy_before, energy_after), 1e-9)
    mask_base = distances >= BAND_SHIFT_DISTANCE
    persistent = mask_base & np.append(mask_base[1:], False)

    mask = (mask_base & persistent & (loudness_ratio >= BAND_SHIFT_ENERGY_RATIO)
            & (energies[idx] >= floor))
    hot = idx[mask]
    if hot.size == 0:
        return []

    min_gap = max(1, int(BAND_SHIFT_MIN_GAP * rate))
    events = []
    last = -min_gap
    for position in hot:
        if position - last < min_gap:
            if events and distances[position - idx[0]] > events[-1]["meta"]["distance"]:
                events[-1] = _band_event(signals, float(position), float(distances[position - idx[0]]))
            continue
        last = position
        events.append(_band_event(signals, float(position), float(distances[position - idx[0]])))
    return events


def _band_event(signals: dict, position: float, distance: float):
    return {
        "kind": "band_shift",
        "t0": float(signals["analyzed_from"]) + position / signals["band_rate"],
        "t1": float(signals["analyzed_from"]) + position / signals["band_rate"],
        "strength": float(np.clip((distance - BAND_SHIFT_DISTANCE) / BAND_SHIFT_SPAN, 0.0, 1.0)),
        "source": "audio",
        "tier": TIER_SIGNAL,
        "meta": {"distance": round(distance, 3)},
    }


def rms_event_features(values, window=61):
    """Cheap 1 Hz novelty, not a sound classifier. No FFT or extra media pass.

    A rolling median ignores isolated shots; a local MAD rejects ordinary noisy action.
    Regular attacks are marked as rhythmic, never labelled as music with certainty.
    """
    values = np.nan_to_num(np.asarray(values, dtype=np.float32).ravel(),
                           nan=0., posinf=0., neginf=0.)
    values = np.maximum(values, 0.)
    if not values.size:
        return dict(ratio=values, novelty=values, attack=values, rhythmic=values)
    window = max(3, min(int(window) | 1, (len(values) // 2) * 2 + 1))
    baseline = median_filter(values, size=window, mode="nearest")
    deviation = median_filter(np.abs(values - baseline), size=window, mode="nearest")
    floor = max(1e-6, float(np.max(values)) * 1e-4)
    scale = np.maximum(baseline + 2. * deviation, floor)
    ratio = np.clip(values / scale, 0., 12.)
    novelty = np.clip((ratio - 1.) / 3., 0., 1.)
    attack = np.clip(np.diff(values, prepend=values[0]) / scale / 3., 0., 1.)
    rhythmic = np.zeros(len(values), dtype=np.float32)
    peaks, _ = find_peaks(attack, height=.15, distance=1)
    # A bounded local list reuses the same rhythm test as event clustering.
    for index in range(5, len(peaks)):
        recent = peaks[index - 5:index + 1]
        gap = max(1., float(np.median(np.diff(recent))))
        cluster = [{"t0": float(t) / gap} for t in recent]
        if gap <= 10. and _rhythm(cluster) >= PERIODIC_CLUSTER:
            rhythmic[recent[0]:recent[-1] + 1] = 1.
    return dict(ratio=ratio, novelty=novelty, attack=attack, rhythmic=rhythmic)


def _detect_music_like(signals: dict):
    """ЭВРИСТИКА, не классификация: регулярность онсетов.

    Помечается tier="heuristic" и сама по себе клип не создаёт.
    """
    onsets = signals["onsets"]
    if len(onsets) < MUSIC_MIN_ONSETS:
        return []
    times = [t for t, _ in onsets]
    window = MUSIC_WINDOW
    events = []
    inside = False
    start_t = None
    right = 0
    for index in range(len(times)):
        right = max(right, index)
        while right < len(times) and times[right] - times[index] <= window:
            right += 1
        window_times = times[index:right]
        if len(window_times) >= MUSIC_MIN_ONSETS:
            diffs = np.diff(window_times)
            cv = float(np.std(diffs) / max(np.mean(diffs), 1e-6)) if diffs.size else 1.0
            regular = cv <= MUSIC_REGULARITY
        else:
            regular = False
        if regular and not inside:
            inside = True
            start_t = times[index]
        elif not regular and inside:
            inside = False
            if times[index] - start_t >= window:
                events.append(_heuristic_span(start_t, times[index]))
    if inside and times and times[-1] - start_t >= window:
        events.append(_heuristic_span(start_t, times[-1] + MUSIC_STOP_QUIET))
    return events


def _heuristic_span(start_t: float, end_t: float):
    return {
        "kind": "music_like",
        "t0": float(start_t),
        "t1": float(end_t),
        "strength": 0.5,
        "source": "audio",
        "tier": TIER_HEURISTIC,
        "meta": {"note": "периодичность онсетов, не классификатор"},
    }


# ─── Кандидаты ──────────────────────────────────────────────────────────────

def _rhythm(cluster) -> float:
    """0…1: насколько события образуют ровный ритм (музыка/дробь, а не смысл).

    Опираться на CV всех интервалов нельзя: пропуск одного удара уже ломает его.
    Здесь — доля интервалов, близких к медиане: у ритма она высокая, у речи — нет.
    """
    if len(cluster) < 6:
        return 0.0
    diffs = np.diff([event["t0"] for event in cluster])
    if diffs.size == 0:
        return 0.0
    median = float(np.median(diffs))
    if median <= 0.05 or median > 1.5:
        return 0.0
    return float(np.mean(np.abs(diffs - median) <= 0.35 * median))


def build_audio_candidates(events, signals: dict, target_len: float = 40.0,
                           tail: float = TAIL_SECONDS):
    """События → окна клипов. Слабые и «просто ритмичные» кластеры отбрасываются."""
    base = float(signals["analyzed_from"])
    duration = float(signals["duration"])
    limit = base + duration
    usable = [e for e in events if e.get("tier") == TIER_SIGNAL and e["strength"] >= EVENT_MIN_STRENGTH]
    if not usable:
        return []

    usable.sort(key=lambda event: event["t0"])
    clusters = []
    for event in usable:
        if clusters:
            current = clusters[-1]
            if (event["t0"] - current[-1]["t0"] <= CLUSTER_GAP
                    and event["t0"] - current[0]["t0"] <= CLUSTER_MAX_SPAN):
                current.append(event)
                continue
        clusters.append([event])

    silence_starts = [pair[0] for pair in signals.get("silence") or []]
    candidates = []
    for cluster in clusters:
        weight = sum(event["strength"] for event in cluster) or 1.0
        centre = sum(event["t0"] * event["strength"] for event in cluster) / weight
        s_max = max(event["strength"] for event in cluster)
        structural = any(event["kind"] == "silence_break"
                         or (event["kind"] == "energy_jump" and event["strength"] >= 0.5)
                         for event in cluster)
        if _rhythm(cluster) >= PERIODIC_CLUSTER and not structural:
            continue        # ровный ряд ударов без смены — это фон, а не момент

        start = centre - target_len * 0.35
        snapped = _snap_start(start, silence_starts, base, limit)
        if snapped is not None:
            start = snapped
        start = max(base, min(start, limit))
        end = min(limit, start + target_len + tail)
        if end - start < 1.0:
            continue

        candidate = {
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "events": [{"kind": e["kind"], "t0": round(e["t0"], 3),
                        "strength": round(e["strength"], 3)} for e in cluster],
            "s_max": round(s_max, 3),
        }
        candidate["score"] = score_audio_candidate(candidate, signals)
        candidate["features"] = _candidate_features(candidate, signals)
        candidates.append(candidate)

    return candidates


def _snap_start(start: float, silence_starts, base: float, limit: float):
    """Притягивает старт к началу тишины в пределах ±SNAP_WINDOW."""
    best = None
    for moment in silence_starts:
        if abs(moment - start) <= SNAP_WINDOW:
            if best is None or abs(moment - start) < abs(best - start):
                best = moment
    if best is None:
        return None
    return max(base, min(best, limit))


def _candidate_features(candidate: dict, signals: dict):
    strengths = sorted((e["strength"] for e in candidate["events"]), reverse=True)
    window = _slice(signals, candidate["start"], candidate["end"])
    dynamics = 0.0
    if window.size:
        p95, p5 = np.percentile(window, 95), np.percentile(window, 5)
        dynamics = float(np.clip((p95 - p5) / 24.0, 0.0, 1.0))
    return {
        "s_max": round(strengths[0], 3) if strengths else 0.0,
        "s_top3": round(float(np.mean(strengths[:3])), 3) if strengths else 0.0,
        "dynamics": round(dynamics, 3),
        "event_kinds": sorted({e["kind"] for e in candidate["events"]}),
    }


def score_audio_candidate(candidate: dict, signals: dict) -> int:
    """Абсолютный скор 0…100. Никаких перцентилей — только физика сигнала."""
    strengths = sorted((e["strength"] for e in candidate["events"]), reverse=True)
    s_max = strengths[0] if strengths else 0.0
    s_top3 = float(np.mean(strengths[:3])) if strengths else 0.0
    window = _slice(signals, candidate["start"], candidate["end"])
    dynamics = 0.0
    if window.size:
        p95, p5 = np.percentile(window, 95), np.percentile(window, 5)
        dynamics = float(np.clip((p95 - p5) / 24.0, 0.0, 1.0))
    score = 100.0 * (0.60 * s_max + 0.25 * s_top3 + 0.15 * dynamics)
    return int(round(max(0.0, min(100.0, score))))


def select_audio_candidates(candidates, max_clips: int = 0, floor: int = CANDIDATE_FLOOR):
    """Гейт 1 (абсолютный порог) → NMS → лимит → хронология."""
    kept = [c for c in candidates if c.get("score", 0) >= floor and c.get("s_max", 0) >= EVENT_MIN_STRENGTH]
    kept.sort(key=lambda c: c["score"], reverse=True)

    picked = []
    for candidate in kept:
        clash = False
        for other in picked:
            overlap = min(candidate["end"], other["end"]) - max(candidate["start"], other["start"])
            if overlap <= 0:
                continue
            span = min(candidate["duration"], other["duration"])
            if span > 0 and overlap / span > NMS_OVERLAP:
                clash = True
                break
        if not clash:
            picked.append(candidate)

    if max_clips and max_clips > 0:
        picked = picked[:int(max_clips)]
    picked.sort(key=lambda c: c["start"])
    return picked


# ─── Удобная точка входа ────────────────────────────────────────────────────

def audio_event_candidates(wav_path: str, offset: float = 0.0, duration: float = None,
                           target_len: float = 40.0, max_clips: int = 0,
                           fingerprint: str = "", cache_dir: str = None,
                           signals: dict = None):
    """WAV → клип-кандидаты в абсолютном времени источника.

    Возвращает список dict с полями start/end/duration/score/events/features —
    ровно те, что понимает рендер (title добавляет вызывающая сторона).
    """
    span = "full" if not duration else "%.3f_%.3f" % (float(offset), float(duration))
    bundle = signals
    if bundle is None and fingerprint:
        bundle = load_audio_signals(fingerprint, span, cache_dir)
    if bundle is None:
        bundle = analyze_audio_signals(wav_path, start=offset, duration=duration)
        if fingerprint:
            save_audio_signals(bundle, fingerprint, span, cache_dir)
    events = detect_audio_events(bundle)
    candidates = build_audio_candidates(events, bundle, target_len=target_len)
    return select_audio_candidates(candidates, max_clips=max_clips)
