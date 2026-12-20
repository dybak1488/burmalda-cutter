"""CPU-only candidate features prepared once per analysis; scores are heuristics, not probabilities."""

from bisect import bisect_left
import re

import numpy as np

from moments.audio_events import rms_event_features

PROFILES = {
    "game": dict(label="CS2 / игровой стрим", motion=.4, speech=.80,
                 instruction="Важны необычное событие и реакция; обычная стрельба не хайлайт."),
    "talk": dict(label="Разговорный стрим", motion=.1, speech=.80,
                 instruction="Важны юмор, эмоция, история с развязкой и понятный контекст."),
    "podcast": dict(label="Подкаст", motion=0., speech=1.,
                    instruction="Важны законченная мысль, конкретный вывод и понятность без контекста; движение не критерий."),
}
DEFAULT_PROFILE = "game"
HOOK_TOKENS = frozenset(
    "как почему зачем секрет ошибка правда никогда главное смотри важно невероятно "
    "лайфхак факт проблема причина хитрость смысл запомни "
    "what bro clip clutch insane omg wtf".split()
) | frozenset({"no way"})


class CandidateScorer:
    # A chat spike corroborates an on-screen event, but is a bonus, never a substitute
    # for speech/audio/motion evidence.
    CHAT_BONUS_MAX = 18.0

    def __init__(self, words, rms, motion, time_offset=0., profile=DEFAULT_PROFILE,
                 chat_msgs_per_sec=None, **kwargs):
        if chat_msgs_per_sec is None:
            chat_msgs_per_sec = kwargs.pop("chat_peaks", None)
        if chat_msgs_per_sec is None:
            chat_msgs_per_sec = kwargs.pop("msgs_per_sec", None)
        self.words = sorted(words or [], key=lambda word: word["start"])
        self.starts = [word["start"] for word in self.words]
        self.offset = float(time_offset)
        self.profile = profile if profile in PROFILES else DEFAULT_PROFILE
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
        motion_weight = PROFILES[self.profile]["motion"]
        # Single-modality novelty remains useful; agreement supplies corroboration.
        visual = motion_peak * min(1., motion_weight / .4)
        dynamics = min(100., 90. * max(sound_peak, visual) + 10. * min(sound_peak, visual))
        speech_score = (25. + 30. * hook_strength + 20. * pacing + 20. * completion) if words else 0.
        coverage = min(1., len(words) / max(1., duration * .8))
        speech_weight = PROFILES[self.profile]["speech"] * coverage
        # Keep at least 20% weight for audio/motion dynamics on game and talk streams,
        # so a loud emotional reaction is not buried under dense background speech.
        if self.profile in ("game", "talk"):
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
                        rhythmic=round(rhythmic, 3), profile=self.profile)
        if self.chat is not None:
            features["chat_peak"] = round(chat_peak, 3)
            features["chat_bonus"] = round(chat_bonus, 3)
        return features

    def score(self, start, end):
        return self.features(start, end)["score"]
