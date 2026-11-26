"""Тесты Audio Event Analysis (этап 1).

Синтетика генерируется в памяти, поэтому тесты не требуют ffmpeg, сети и моделей.
Запуск из корня проекта:
    python -m unittest discover -s tests -v
"""

import os
import shutil
import tempfile
import unittest

import numpy as np
import scipy.io.wavfile as wavfile

from moments import audio_events as ae

RATE = ae.SAMPLE_RATE


def write_wav(path, samples, rate=RATE):
    data = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    wavfile.write(path, rate, (data * 32767.0).astype(np.int16))


def silence(seconds):
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def tone(seconds, freq=440.0, amp=0.3):
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def burst_train(seconds, bpm=120.0, amp=0.7):
    """Ритмичные удары: короткий шумовой всплеск с затуханием."""
    length = int(seconds * RATE)
    out = np.zeros(length, dtype=np.float32)
    period = 60.0 / bpm
    rng = np.random.default_rng(1234)
    t = 0.0
    while t < seconds:
        start = int(t * RATE)
        size = int(0.06 * RATE)
        envelope = np.exp(-np.linspace(0, 6, size)).astype(np.float32)
        noise = rng.normal(0, 1, size).astype(np.float32)
        out[start:start + size] += (amp * envelope * noise)[:max(0, min(size, length - start))]
        t += period
    return out


def single_burst(seconds, at=2.0, amp=0.8):
    out = silence(seconds)
    start = int(at * RATE)
    size = int(0.08 * RATE)
    envelope = np.exp(-np.linspace(0, 6, size)).astype(np.float32)
    rng = np.random.default_rng(7)
    out[start:start + size] = amp * envelope * rng.normal(0, 1, size).astype(np.float32)
    return out


class AudioCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ae_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def wav(self, samples, name="a.wav"):
        path = os.path.join(self.tmp, name)
        write_wav(path, samples)
        return path

    def analyse(self, samples, offset=0.0, duration=None):
        path = self.wav(samples)
        signals = ae.analyze_audio_signals(path, start=offset, duration=duration)
        events = ae.detect_audio_events(signals)
        return signals, events

    def candidates(self, samples, offset=0.0, target_len=40.0, max_clips=0):
        path = self.wav(samples)
        return ae.audio_event_candidates(path, offset=offset, target_len=target_len,
                                         max_clips=max_clips, cache_dir=self.tmp)


class SignalTests(AudioCase):
    def test_silence_then_tone_gives_single_onset(self):
        samples = np.concatenate([silence(3.0), tone(2.0), silence(3.0)])
        signals, events = self.analyse(samples)
        onsets = [e for e in events if e["kind"] == "loud_onset"]
        self.assertEqual(len(onsets), 1, "всплеск должен дать ровно один онсет")
        self.assertAlmostEqual(onsets[0]["t0"], 3.0, delta=0.08)
        self.assertGreater(onsets[0]["strength"], 0.5)

    def test_constant_tone_has_no_events(self):
        signals, events = self.analyse(tone(10.0, amp=0.3))
        self.assertEqual(events, [], "ровный тон — это не событие")

    def test_steady_noise_gives_no_candidates(self):
        rng = np.random.default_rng(11)
        samples = (0.2 * rng.normal(0, 1, int(10 * RATE))).astype(np.float32)
        candidates = self.candidates(samples)
        self.assertEqual(candidates, [], "шум не должен превращаться в клипы")

    def test_very_quiet_recording_does_not_crash(self):
        samples = tone(5.0, amp=0.002)
        signals, events = self.analyse(samples)
        self.assertIsInstance(events, list)

    def test_empty_file(self):
        path = os.path.join(self.tmp, "empty.wav")
        wavfile.write(path, RATE, np.zeros(0, dtype=np.int16))
        signals = ae.analyze_audio_signals(path)
        self.assertEqual(signals["rms_db"].size, 0)
        self.assertEqual(ae.detect_audio_events(signals), [])
        self.assertEqual(ae.build_audio_candidates([], signals), [])

    def test_file_shorter_than_one_frame(self):
        path = os.path.join(self.tmp, "tiny.wav")
        write_wav(path, np.zeros(400, dtype=np.float32))
        signals = ae.analyze_audio_signals(path)
        self.assertEqual(ae.detect_audio_events(signals), [])


class EventTests(AudioCase):
    def test_loudness_step_is_detected(self):
        samples = np.concatenate([tone(3.0, amp=0.05), tone(3.0, amp=0.4)])
        signals, events = self.analyse(samples)
        jumps = [e for e in events if e["kind"] == "energy_jump"]
        self.assertTrue(jumps, "ступень громкости обязана дать energy_jump")
        self.assertAlmostEqual(jumps[0]["t0"], 3.0, delta=0.35)
        self.assertGreaterEqual(jumps[0]["strength"], ae.EVENT_MIN_STRENGTH)

    def test_band_shift_is_detected(self):
        samples = np.concatenate([tone(3.0, freq=100.0, amp=0.3), tone(3.0, freq=3000.0, amp=0.3)])
        signals, events = self.analyse(samples)
        shifts = [e for e in events if e["kind"] == "band_shift"]
        self.assertTrue(shifts, "смена полосы обязана детектироваться")
        self.assertTrue(any(abs(e["t0"] - 3.0) < 0.6 for e in shifts))

    def test_music_like_is_marked_as_heuristic(self):
        samples = np.concatenate([silence(2.0), burst_train(20.0)])
        signals, events = self.analyse(samples)
        heuristic = [e for e in events if e["kind"] == "music_like"]
        self.assertTrue(heuristic, "ритмичный трейн должен дать эвристику")
        for event in heuristic:
            self.assertEqual(event["tier"], ae.TIER_HEURISTIC)
            self.assertIn("не классификатор", event["meta"]["note"])

    def test_heuristic_alone_does_not_make_a_candidate(self):
        signals = ae.analyze_audio_signals(self.wav(tone(5.0)))
        only_heuristic = [ae._heuristic_span(1.0, 4.0)]
        self.assertEqual(ae.build_audio_candidates(only_heuristic, signals), [])

    def test_weak_peak_does_not_make_a_candidate(self):
        samples = tone(6.0, amp=0.2)
        ramp = np.ones_like(samples)
        ramp[len(ramp) // 2:] = 1.25           # микро-подъём вместо события
        candidates = self.candidates(samples * ramp)
        self.assertEqual(candidates, [], "слабый всплеск не должен становиться клипом")


class CandidateTests(AudioCase):
    def test_single_sharp_sound_produces_one_candidate(self):
        candidates = self.candidates(single_burst(8.0, at=4.0))
        self.assertEqual(len(candidates), 1)
        self.assertGreaterEqual(candidates[0]["score"], ae.CANDIDATE_FLOOR)
        self.assertLessEqual(candidates[0]["start"], 4.0)
        self.assertGreaterEqual(candidates[0]["end"], 4.0)

    def test_periodic_music_does_not_flood_with_duplicates(self):
        samples = np.concatenate([silence(2.0), burst_train(88.0, bpm=120.0)])
        signals, events = self.analyse(samples)
        onsets = [e for e in events if e["kind"] == "loud_onset"]
        candidates = ae.select_audio_candidates(
            ae.build_audio_candidates(events, signals, target_len=40.0))

        self.assertGreater(len(onsets), 50, "удары должны детектироваться как онсеты")
        self.assertLessEqual(len(candidates), 2,
                            "ровный ритм не должен превращаться во множество клипов")
        for candidate in candidates:
            self.assertGreaterEqual(candidate["duration"], 1.0)
        if len(candidates) > 1:
            gaps = [b["start"] - a["start"] for a, b in zip(candidates, candidates[1:])]
            self.assertTrue(all(gap >= 8.0 for gap in gaps), "дубли не ближе 8 секунд")

    def test_candidate_is_clamped_and_has_tail(self):
        samples = np.concatenate([silence(1.0), single_burst(2.0, at=1.0), silence(1.0)])
        candidates = self.candidates(samples, target_len=10.0)
        self.assertTrue(candidates)
        candidate = candidates[0]
        self.assertGreaterEqual(candidate["start"], 0.0)
        self.assertLessEqual(candidate["end"], 4.0 + 1e-6)
        self.assertAlmostEqual(candidate["end"], 4.0, delta=0.05)

    def test_tail_is_added_when_room_allows(self):
        samples = np.concatenate([silence(1.0), single_burst(2.0, at=1.0), silence(20.0)])
        candidates = self.candidates(samples, target_len=10.0)
        candidate = candidates[0]
        unclamped = candidate["start"] + 10.0 + ae.TAIL_SECONDS
        self.assertAlmostEqual(candidate["end"], unclamped, delta=0.05)

    def test_floor_filters_weak_candidates(self):
        strong = {"start": 0.0, "end": 10.0, "duration": 10.0, "score": 80, "s_max": 0.9, "events": []}
        weak = {"start": 20.0, "end": 30.0, "duration": 10.0, "score": 30, "s_max": 0.2, "events": []}
        picked = ae.select_audio_candidates([strong, weak])
        self.assertEqual(len(picked), 1, "ниже абсолютного порога клипов быть не должно")

    def test_overlapping_candidates_are_deduplicated(self):
        a = {"start": 0.0, "end": 20.0, "duration": 20.0, "score": 90, "s_max": 0.9, "events": []}
        b = {"start": 5.0, "end": 25.0, "duration": 20.0, "score": 80, "s_max": 0.8, "events": []}
        c = {"start": 60.0, "end": 80.0, "duration": 20.0, "score": 70, "s_max": 0.7, "events": []}
        picked = ae.select_audio_candidates([a, b, c])
        self.assertEqual([round(item["start"]) for item in picked], [0, 60])

    def test_max_clips_limit(self):
        items = [{"start": float(i * 30), "end": float(i * 30 + 20), "duration": 20.0,
                  "score": 90 - i, "s_max": 0.9, "events": []} for i in range(5)]
        picked = ae.select_audio_candidates(items, max_clips=2)
        self.assertEqual(len(picked), 2)


class TimecodeTests(AudioCase):
    def test_manual_interval_offsets_all_timestamps(self):
        samples = np.concatenate([silence(3.0), tone(2.0), silence(3.0)])
        local_signals, local_events = self.analyse(samples)
        offset_signals, offset_events = self.analyse(samples, offset=100.0)

        local_onset = [e for e in local_events if e["kind"] == "loud_onset"][0]["t0"]
        offset_onset = [e for e in offset_events if e["kind"] == "loud_onset"][0]["t0"]
        self.assertAlmostEqual(offset_onset - local_onset, 100.0, delta=0.02)
        self.assertEqual(offset_signals["analyzed_from"], 100.0)

        candidates = ae.audio_event_candidates(self.wav(samples), offset=100.0,
                                               target_len=40.0, cache_dir=self.tmp)
        self.assertTrue(candidates)
        self.assertGreaterEqual(candidates[0]["start"], 100.0)
        self.assertLessEqual(candidates[0]["end"], 108.0 + 1e-6)

    def test_events_never_exceed_duration_window(self):
        samples = np.concatenate([silence(1.0), single_burst(3.0, at=1.0), silence(1.0)])
        signals, events = self.analyse(samples, offset=50.0)
        for event in events:
            self.assertGreaterEqual(event["t0"], 50.0 - 1e-6)
            self.assertLessEqual(event["t1"], 55.0 + 1e-6)


class CacheTests(AudioCase):
    def test_roundtrip(self):
        samples = np.concatenate([silence(1.0), single_burst(2.0, at=1.0), silence(2.0)])
        path = self.wav(samples)
        signals = ae.analyze_audio_signals(path)
        ae.save_audio_signals(signals, "fp123", "full", self.tmp)
        loaded = ae.load_audio_signals("fp123", "full", self.tmp)

        self.assertIsNotNone(loaded)
        np.testing.assert_allclose(loaded["rms_db"], signals["rms_db"], rtol=1e-5)
        np.testing.assert_allclose(loaded["flux"], signals["flux"], rtol=1e-5)
        self.assertEqual(loaded["analyzed_from"], signals["analyzed_from"])
        self.assertEqual(len(loaded["onsets"]), len(signals["onsets"]))

    def test_foreign_schema_is_a_miss(self):
        samples = tone(3.0)
        path = self.wav(samples)
        signals = ae.analyze_audio_signals(path)
        ae.save_audio_signals(signals, "fp1", "full", self.tmp)
        npz_path, json_path = ae.cache_paths("fp1", "full", self.tmp)
        with open(json_path, "r", encoding="utf-8") as handle:
            meta = __import__("json").load(handle)
        meta["schema"] = ae.SCHEMA + 1
        with open(json_path, "w", encoding="utf-8") as handle:
            __import__("json").dump(meta, handle)
        self.assertIsNone(ae.load_audio_signals("fp1", "full", self.tmp))

    def test_corrupted_cache_is_a_miss(self):
        npz_path, json_path = ae.cache_paths("fp2", "full", self.tmp)
        os.makedirs(self.tmp, exist_ok=True)
        with open(npz_path, "wb") as handle:
            handle.write(b"not a npz")
        with open(json_path, "w", encoding="utf-8") as handle:
            handle.write("{broken")
        self.assertIsNone(ae.load_audio_signals("fp2", "full", self.tmp))

    def test_different_span_is_a_different_key(self):
        full_npz, _ = ae.cache_paths("fp3", "full", self.tmp)
        span_npz, _ = ae.cache_paths("fp3", "10.000_20.000", self.tmp)
        self.assertNotEqual(full_npz, span_npz)

    def test_cache_is_used_on_second_call(self):
        samples = np.concatenate([silence(1.0), single_burst(2.0, at=1.0), silence(6.0)])
        path = self.wav(samples)
        first = ae.audio_event_candidates(path, target_len=20.0, fingerprint="fpc",
                                          cache_dir=self.tmp)
        self.assertTrue(os.listdir(self.tmp))
        second = ae.audio_event_candidates(path, target_len=20.0, fingerprint="fpc",
                                           cache_dir=self.tmp)
        self.assertEqual([c["start"] for c in first], [c["start"] for c in second])


class DeterminismTests(AudioCase):
    def test_two_runs_are_identical(self):
        samples = np.concatenate([silence(2.0), burst_train(30.0), silence(2.0)])
        path = self.wav(samples)
        first = ae.audio_event_candidates(path, target_len=40.0, cache_dir=self.tmp)
        second = ae.audio_event_candidates(path, target_len=40.0, cache_dir=self.tmp)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
