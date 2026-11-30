"""Compare fixed-window ranking on labelled JSON features, without video/models/network.

Usage: python -B tools/evaluate_selection.py [dataset.json] [--stress-hours 4]
Use real 1 Hz rms/motion arrays and Whisper words in the same format for real evaluations.
Window labels must be assigned by a person, independently of the score.
This measures ranking of supplied windows, NOT candidate-generation recall or viral success.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moments.scoring import CandidateScorer
from moments.audio_events import rms_event_features, _detect_music_like

# Frozen pre-C heuristic, kept only for a reproducible comparison (never used by the app).
LEGACY_HOOKS = set("как почему зачем что где когда кто сколько секрет ошибка правда никогда главное топ смотри знаешь важно невероятно лайфхак факт проблема причина хитрость смысл понять выяснить внимание запомни".split())


def legacy_score(words, rms, motion, start, end, offset=0.):
    duration = end - start
    if duration <= 0:
        return 0
    inside = [w for w in words if start <= w["start"] <= end]
    hook = [w for w in inside if w["start"] <= start + 5.]
    text = " ".join(w["word"].lower() for w in hook)
    hook_score = min(100., sum(token in text for token in LEGACY_HOOKS) * 30.
                     + (30. if "?" in text or "!" in text else 0.) + len(hook) * 4.)
    density = min(100., len(inside) / duration / 3.2 * 85.)
    first, last = max(0, math.floor(start - offset)), max(0, math.ceil(end - offset))
    sound_score, motion_score = 50., 50.
    segment = rms[first:last]
    if segment.size:
        baseline = float(np.mean(rms)) or .01
        sound_score = min(100., float(segment.mean()) / baseline * 50.
                          + float(segment.max()) / baseline * 30.)
    segment = motion[first:last]
    if segment.size:
        baseline = float(np.mean(motion)) or 1.
        motion_score = min(100., float(segment.mean()) / baseline * 70.)
    if not inside:
        return round(.6 * sound_score + .4 * motion_score)
    return round(.35 * hook_score + .30 * density + .20 * sound_score + .15 * motion_score)


def load_case(case):
    count = int(case["duration"])
    offset = float(case.get("offset", 0.))
    rms = np.asarray(case.get("rms", np.ones(count)), dtype=np.float32)
    motion = np.asarray(case.get("motion", np.ones(count)), dtype=np.float32)
    for start, end, value in case.get("rms_spans", []):
        rms[int(start):int(end)] = value
    for name, curve in (("rms", rms), ("motion", motion)):
        for index, value in case.get(name + "_events", []):
            curve[int(index)] = value
    periodic = case.get("rms_periodic")
    if periodic:
        rms[periodic["start"]:periodic["end"]:periodic["step"]] = periodic["value"]
    words = list(case.get("words", []))
    for span in case.get("speech", []):
        count = span["count"]
        text = [span["first"]] + [span["body"]] * max(0, count - 2) + [span["last"]]
        step = (span["end"] - span["start"]) / count
        words.extend(dict(word=word, start=span["start"] + index * step,
                          end=span["start"] + (index + .7) * step)
                     for index, word in enumerate(text))
    return words, rms, motion, offset


def evaluate(dataset):
    top_k = int(dataset.get("top_k", 1))
    threshold = float(dataset.get("threshold", 75))
    totals = {name: dict(tp=0, fp=0, positives=0, ranked_tp=0, ranked_n=0,
                        ranked_positive=0, seconds=0.) for name in ("legacy", "current")}
    details = []
    for case in dataset["cases"]:
        words, rms, motion, offset = load_case(case)
        windows = case["windows"]
        relevant = sum(w["relevant"] for w in windows)
        started = time.perf_counter()
        scorer = CandidateScorer(words, rms, motion, offset, case.get("profile", "game"))
        preparation = time.perf_counter() - started
        scores = {}
        for name in totals:
            started = time.perf_counter()
            scores[name] = [(scorer.score(w["start"], w["end"]) if name == "current"
                             else legacy_score(words, rms, motion, w["start"], w["end"], offset))
                            for w in windows]
            totals[name]["seconds"] += time.perf_counter() - started + (preparation if name == "current" else 0.)
            kept = [i for i, score in enumerate(scores[name]) if score >= threshold]
            totals[name]["tp"] += sum(windows[i]["relevant"] for i in kept)
            totals[name]["fp"] += sum(not windows[i]["relevant"] for i in kept)
            totals[name]["positives"] += relevant
            # Ranking metrics exclude cases with no positives; threshold metrics retain them.
            if relevant:
                ranked = sorted(range(len(windows)), key=lambda i: (-scores[name][i], windows[i]["start"]))[:top_k]
                totals[name]["ranked_tp"] += sum(windows[i]["relevant"] for i in ranked)
                totals[name]["ranked_n"] += len(ranked)
                totals[name]["ranked_positive"] += relevant
        details.append(dict(id=case["id"], scores=scores))
    report = {}
    for name, total in totals.items():
        report[name] = dict(
            precision_at_threshold=round(total["tp"] / max(1, total["tp"] + total["fp"]), 4),
            recall_at_threshold=round(total["tp"] / max(1, total["positives"]), 4),
            precision_at_k=round(total["ranked_tp"] / max(1, total["ranked_n"]), 4),
            recall_at_k=round(total["ranked_tp"] / max(1, total["ranked_positive"]), 4),
            elapsed_seconds=round(total["seconds"], 6))
    return dict(kind=dataset.get("kind", "user-labelled"), top_k=top_k,
                threshold=threshold, metrics=report, cases=details)


def stress(hours):
    seconds = int(hours * 3600)
    rng = np.random.default_rng(7)
    rms = np.maximum(.01, rng.normal(.1, .005, seconds)).astype(np.float32)
    rms[90::120] = .6
    words = [dict(word="реплика", start=float(index), end=index + .5)
             for index in range(seconds)]
    started = time.perf_counter()
    scorer = CandidateScorer(words, rms, rms)
    preparation = time.perf_counter() - started
    started = time.perf_counter()
    scores = [scorer.score(t, t + 40) for t in range(0, max(1, seconds - 40), 10)]
    ranking = time.perf_counter() - started
    started = time.perf_counter()
    rms_event_features(np.tile([.1, .6], seconds // 2))
    periodic = time.perf_counter() - started
    onsets = [[index / 4., .8] for index in range(seconds * 4)]
    started = time.perf_counter()
    _detect_music_like({"onsets": onsets})
    music = time.perf_counter() - started
    return dict(hours=hours, candidates=len(scores), prepare_seconds=round(preparation, 4),
                score_seconds=round(ranking, 4), periodic_feature_seconds=round(periodic, 4),
                music_heuristic_seconds=round(music, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "tests/fixtures/selection_benchmark.json"))
    parser.add_argument("--stress-hours", type=float, default=0.)
    args = parser.parse_args()
    with open(args.dataset, encoding="utf-8") as handle:
        report = evaluate(json.load(handle))
    if args.stress_hours > 0:
        report["stress"] = stress(args.stress_hours)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
