"""CPU-only candidate features prepared once per analysis; scores are heuristics, not probabilities."""

from bisect import bisect_left
import math
import re

import numpy as np

from moments.audio_events import rms_event_features

PROFILES = {
    "auto": dict(label="🤖 Авто (определяет LLM)", motion=.25, speech=.80,
                 instruction="Универсальный профиль: тип контента, вес движения и критерии отбора "
                             "подбираются под конкретное видео; не предполагай заранее игру, "
                             "подкаст или разговор."),
    "game": dict(label="CS2 / игровой стрим", motion=.4, speech=.80,
                 instruction="Важны необычное событие и реакция; обычная стрельба не хайлайт."),
    "talk": dict(label="Разговорный стрим", motion=.1, speech=.80,
                 instruction="Важны юмор, эмоция, история с развязкой и понятный контекст."),
    "podcast": dict(label="Подкаст", motion=0., speech=1.,
                    instruction="Важны законченная мысль, конкретный вывод и понятность без контекста; движение не критерий."),
}
DEFAULT_PROFILE = "game"
AUTO_PROFILE = "auto"
AUTO_DEFAULT_MOTION_WEIGHT = float(PROFILES[AUTO_PROFILE]["motion"])
HOOK_TOKENS = frozenset(
    "как почему зачем секрет ошибка правда никогда главное смотри важно невероятно "
    "лайфхак факт проблема причина хитрость смысл запомни "
    "what bro clip clutch insane omg wtf".split()
) | frozenset({"no way"})


def _normalise_motion_weight(value):
    """Finite float in [0, 1], or None when the value cannot be used as a weight."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip().replace(",", ".")
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(number):
        return None
    return max(0.0, min(1.0, number))


def _curve_dynamics(curve) -> float:
    """Coefficient of variation of a 1 Hz signal; zero for flat/missing curves."""
    try:
        values = np.asarray(curve if curve is not None else [], dtype=float).ravel()
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if values.size < 2:
        return 0.0
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    mean = float(values.mean())
    if mean <= 1e-9:
        return 0.0
    std = float(values.std())
    if not math.isfinite(std):
        return 0.0
    return min(std / mean, 10.0)


def activity_summary(words, rms_per_sec, visual_motion_per_sec, duration) -> dict:
    """Cheap per-video activity numbers shared by the auto heuristic and its LLM prompt."""
    word_count = 0
    intervals = []
    for item in words or []:
        if isinstance(item, dict):
            text = str(item.get("word") or "").strip()
            if not text:
                continue
            word_count += 1
            try:
                start = float(item.get("start"))
                end = float(item.get("end"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(start) and math.isfinite(end) and end > start:
                intervals.append((start, end))
        elif str(item or "").strip():
            word_count += 1

    speech_seconds = 0.0
    if intervals:
        intervals.sort()
        current_start, current_end = intervals[0]
        for start, end in intervals[1:]:
            if start <= current_end + 0.05:
                current_end = max(current_end, end)
            else:
                speech_seconds += current_end - current_start
                current_start, current_end = start, end
        speech_seconds += current_end - current_start

    try:
        total_duration = float(duration)
    except (TypeError, ValueError):
        total_duration = 0.0
    if not math.isfinite(total_duration) or total_duration <= 0:
        total_duration = max((end for _start, end in intervals), default=0.0)
        for curve in (rms_per_sec, visual_motion_per_sec):
            try:
                total_duration = max(total_duration, float(len(curve)))
            except (TypeError, OverflowError):
                continue
    if not math.isfinite(total_duration) or total_duration < 0:
        total_duration = 0.0

    if word_count and speech_seconds <= 0 and total_duration > 0:
        # Words without timings still say something about speech density.
        speech_seconds = min(total_duration, word_count / 2.5)

    words_per_min = (word_count / (total_duration / 60.0)) if total_duration > 0 else 0.0
    speech_ratio = (min(1.0, speech_seconds / total_duration)
                    if total_duration > 0 and speech_seconds > 0 else 0.0)
    return {
        "duration": round(total_duration, 1),
        "word_count": word_count,
        "words_per_min": round(words_per_min, 1),
        "speech_ratio": round(speech_ratio, 3),
        "audio_cv": round(_curve_dynamics(rms_per_sec), 3),
        "motion_cv": round(_curve_dynamics(visual_motion_per_sec), 3),
    }


def estimate_heuristic_weights(words, rms_per_sec, visual_motion_per_sec, duration) -> dict:
    """Lightweight auto-profile fallback when the LLM is off or unavailable.

    Dense speech pulls the motion weight down; lively sound/frame variance pulls it
    up. The result is only a balanced starting point in ``0.0..1.0``, not a classifier.
    """
    stats = activity_summary(words, rms_per_sec, visual_motion_per_sec, duration)
    words_per_min = float(stats["words_per_min"])
    speech_ratio = float(stats["speech_ratio"])
    audio_cv = float(stats["audio_cv"])
    motion_cv = float(stats["motion_cv"])
    has_words = int(stats["word_count"]) > 0
    has_dynamic_curves = audio_cv > 0.05 or motion_cv > 0.05
    if not has_words and not has_dynamic_curves:
        return {
            "motion_weight": round(AUTO_DEFAULT_MOTION_WEIGHT, 3),
            "content_type": "Смешанный контент: базовый баланс",
        }

    density = max(0.0, min(1.0, words_per_min / 140.0))
    presence = max(0.0, min(1.0, speech_ratio / 0.65))
    speech_pressure = density * presence
    motion_dynamics = max(0.0, min(1.0, motion_cv / 1.2))
    audio_dynamics = max(0.0, min(1.0, audio_cv / 1.2))
    dynamics = 0.65 * motion_dynamics + 0.35 * audio_dynamics

    motion_weight = (0.10
                     + 0.25 * (1.0 - speech_pressure)
                     + 0.45 * dynamics * (1.0 - 0.70 * speech_pressure))
    motion_weight = round(max(0.0, min(1.0, motion_weight)), 3)

    if speech_pressure >= 0.75 or words_per_min >= 120.0:
        content_type = "Подкаст / разговор: плотная речь"
    elif speech_pressure <= 0.28 and dynamics >= 0.45:
        content_type = "Игры / экшен: мало речи, высокая динамика"
    elif speech_pressure >= 0.35 and dynamics >= 0.40:
        content_type = "IRL / микс: речь и динамика"
    elif speech_pressure >= 0.45:
        content_type = "Разговорный стрим: умеренная речь"
    elif dynamics >= 0.55:
        content_type = "Динамичное видео с редкой речью"
    elif speech_pressure < 0.20:
        content_type = "Спокойный визуальный контент"
    else:
        content_type = "Смешанный контент: умеренная речь и динамика"
    return {"motion_weight": motion_weight, "content_type": content_type}


class CandidateScorer:
    # A chat spike corroborates an on-screen event, but is a bonus, never a substitute
    # for speech/audio/motion evidence.
    CHAT_BONUS_MAX = 18.0

    def __init__(self, words, rms, motion, time_offset=0., profile=DEFAULT_PROFILE,
                 chat_msgs_per_sec=None, motion_weight=None, **kwargs):
        if chat_msgs_per_sec is None:
            chat_msgs_per_sec = kwargs.pop("chat_peaks", None)
        if chat_msgs_per_sec is None:
            chat_msgs_per_sec = kwargs.pop("msgs_per_sec", None)
        self.words = sorted(words or [], key=lambda word: word["start"])
        self.starts = [word["start"] for word in self.words]
        self.offset = float(time_offset)
        self.profile = profile if profile in PROFILES else DEFAULT_PROFILE
        override = _normalise_motion_weight(motion_weight)
        self.dynamic_motion_weight = override is not None
        self.motion_weight = (override if override is not None
                              else float(PROFILES[self.profile]["motion"]))
        self.sound = rms_event_features(rms)
        self.motion = rms_event_features(motion)
        self.has_chat = chat_msgs_per_sec is not None
        if self.has_chat:
            self.chat = rms_event_features(chat_msgs_per_sec)
            self.chat_values = np.nan_to_num(
                np.asarray(chat_msgs_per_sec, dtype=np.float32).ravel(),
                nan=0., posinf=0., neginf=0.)
            self.chat_values = np.maximum(self.chat_values, 0.)
        else:
            self.chat = None
            self.chat_values = None

    def clip_words(self, start, end):
        return self.words[bisect_left(self.starts, start):bisect_left(self.starts, end)]

    def _window(self, curve, start, end):
        first = max(0, int(np.floor(start - self.offset)))
        last = min(len(curve), int(np.ceil(end - self.offset)))
        return curve[first:last] if last > first else np.zeros(0)

    def features(self, start, end):
        duration = max(.001, end - start)
        words = self.clip_words(start, end)
        hook = self.clip_words(start, min(end, start + 3.))
        hook_text = " ".join(w["word"].lower() for w in hook)
        tokens = set(re.findall(r"[\w]+", hook_text))
        single_tokens = {token for token in HOOK_TOKENS if " " not in token}
        phrases = [token for token in HOOK_TOKENS if " " in token]
        hook_hits = len(tokens & single_tokens) + sum(1 for phrase in phrases if phrase in hook_text)
        text = " ".join(w["word"] for w in words)
        hook_strength = min(1., hook_hits * .35 + (.2 if "?" in hook_text else 0.))
        # Fast speech stops helping above conversational pace; it is not evidence of insight.
        pace = len(words) / duration
        pacing = min(1., pace / 1.5) * (1. if pace <= 4.5 else max(.5, 4.5 / pace))
        completion = 1. if text.rstrip().endswith((".", "!", "?", "…")) else 0.
        audio = self._window(self.sound["novelty"], start, end)
        movement = self._window(self.motion["novelty"], start, end)
        rhythm = self._window(self.sound["rhythmic"], start, end)
        sound_peak = float(np.max(audio)) if audio.size else 0.
        motion_peak = float(np.max(movement)) if movement.size else 0.
        rhythmic = float(np.mean(rhythm)) if rhythm.size else 0.
        sound_peak *= 1. - .75 * rhythmic
        motion_weight = self.motion_weight
        # Single-modality novelty remains useful; agreement supplies corroboration.
        visual = motion_peak * min(1., motion_weight / .4)
        dynamics = min(100., 90. * max(sound_peak, visual) + 10. * min(sound_peak, visual))
        speech_score = (25. + 30. * hook_strength + 20. * pacing + 20. * completion) if words else 0.
        coverage = min(1., len(words) / max(1., duration * .8))
        speech_weight = PROFILES[self.profile]["speech"] * coverage
        # Keep at least 20% weight for audio/motion dynamics on game and talk streams,
        # so a loud emotional reaction is not buried under dense background speech.
        if self.profile in ("game", "talk", AUTO_PROFILE):
            speech_weight = min(speech_weight, .80)
        # A stray Whisper word must not switch the whole scoring formula.
        score = dynamics * (1. - speech_weight) + speech_score * speech_weight
        chat_peak = 0.0
        chat_bonus = 0.0
        if self.chat is not None:
            chat_window = self._window(self.chat["novelty"], start, end)
            novelty_peak = float(np.max(chat_window)) if chat_window.size else 0.
            raw_window = self._window(self.chat_values, start, end)
            rate_peak = float(np.max(raw_window)) if raw_window.size else 0.
            # A local spike is the strongest signal; a sustained high chat rate
            # still counts at reduced weight.
            activity = min(1., rate_peak / 8.0) * 0.6
            chat_peak = max(0., min(1., max(novelty_peak, activity)))
            # Chat activity is a corroboration bonus only: it nudges close candidates
            # apart and can push a moment over the threshold, but capped at 18 points.
            chat_bonus = self.CHAT_BONUS_MAX * chat_peak
            score += chat_bonus
        if self.profile == "podcast" and not words:
            score *= .55
        features = dict(score=int(round(np.clip(score, 0., 100.))),
                        hook=round(hook_strength, 3), pacing=round(pacing, 3),
                        completion=completion, speech_coverage=round(coverage, 3),
                        sound_peak=round(sound_peak, 3), motion_peak=round(motion_peak, 3),
                        rhythmic=round(rhythmic, 3), motion_weight=round(motion_weight, 3),
                        profile=self.profile)
        if self.chat is not None:
            features["chat_peak"] = round(chat_peak, 3)
            features["chat_bonus"] = round(chat_bonus, 3)
        return features

    def score(self, start, end):
        return self.features(start, end)["score"]
