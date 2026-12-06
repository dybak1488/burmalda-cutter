"""Word-safe manual edits, private render recipes and bounded pending-job ownership."""

import atexit
from contextlib import contextmanager
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid


def shifted_clip(clip, words, edge, delta, minimum, maximum):
    if edge not in ("start", "end") or delta not in (-2, -1, 1, 2):
        raise ValueError("Недопустимый сдвиг границы.")
    start, end = float(clip["start"]), float(clip["end"])
    if not all(math.isfinite(value) for value in (start, end, minimum, maximum)):
        raise ValueError("Некорректные временные границы.")
    spans = sorted((float(w["start"]), float(w["end"])) for w in words
                   if math.isfinite(w["start"]) and math.isfinite(w["end"]) and w["end"] > w["start"])
    low, high = (minimum, end - .05) if edge == "start" else (start + .05, maximum)
    if high < low:
        raise ValueError("Нет места для сдвига границы.")
    target = max(low, min(high, float(clip[edge]) + delta))
    if spans:
        boundaries = sorted(set([minimum, maximum] + [value for span in spans for value in span]))
        # Filter boundaries inside any other word (overlapping Whisper word intervals).
        safe = []
        index, covered_until = 0, float("-inf")
        for value in boundaries:
            while index < len(spans) and spans[index][0] < value - 1e-8:
                covered_until = max(covered_until, spans[index][1])
                index += 1
            if low <= value <= high and covered_until <= value + 1e-8:
                safe.append(value)
        if not safe:
            raise ValueError("Нет безопасной границы слова в разрешённом интервале.")
        target = min(safe, key=lambda value: (abs(value - target), value if delta < 0 else -value))
    result = dict(clip, **{edge: round(target, 3)})
    result["duration"] = result["end"] - result["start"]
    speech = " ".join(w["word"] for w in words if result["start"] <= w["start"] < result["end"])
    result["text"] = speech or "(нет распознанных слов)"
    return result, ("Привязка к границе слова." if spans else "Нет слов Whisper: сдвиг по секундам.")


def save_recipe(folder, job):
    identifier = uuid.uuid4().hex
    os.makedirs(folder, exist_ok=True)
    payload = {key: job[key] for key in ("source", "fingerprint", "words", "minimum", "maximum")}
    payload["version"] = 1
    descriptor, temporary = tempfile.mkstemp(prefix="recipe_", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, os.path.join(folder, identifier + ".json"))
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return identifier


def load_recipe(folder, identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{32}", identifier):
        raise ValueError("Для этого клипа нет рецепта. Укажите исходник и выполните его анализ.")
    path = os.path.join(folder, identifier + ".json")
    if os.path.islink(path) or os.path.getsize(path) > 32 * 1024 * 1024:
        raise ValueError("Недопустимый файл рецепта.")
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Устаревший рецепт перерендера.")
    if not isinstance(data.get("source"), str) or not isinstance(data.get("fingerprint"), str):
        raise ValueError("Повреждён источник рецепта.")
    if not isinstance(data.get("words"), list):
        raise ValueError("Повреждён кэш слов.")
    for word in data["words"]:
        if not isinstance(word, dict) or not isinstance(word.get("word"), str):
            raise ValueError("Повреждён кэш слов.")
        for key in ("start", "end"):
            if not isinstance(word.get(key), (int, float)) or not math.isfinite(word[key]):
                raise ValueError("Некорректное время слова.")
    if not all(isinstance(data.get(key), (int, float)) and math.isfinite(data[key])
               for key in ("minimum", "maximum")) or data["maximum"] <= data["minimum"]:
        raise ValueError("Некорректные границы рецепта.")
    return data


def job_bytes(job):
    """Disk actually held by a pending job: hard-linked sources count once per link."""
    if not job.get("owns_temp"):
        return 0
    total = 0
    for directory, _dirs, files in os.walk(job.get("temp_dir") or ""):
        for name in files:
            try:
                info = os.stat(os.path.join(directory, name))
            except OSError:
                continue
            total += info.st_size // max(info.st_nlink, 1)
    return total


class JobStore:
    """One hour of pending review per session; active renders lease their source files."""
    def __init__(self, limit=32, ttl=3600, max_bytes=6 * 1024 ** 3):
        self.jobs = {}
        self.lock = threading.RLock()
        self.limit, self.ttl = limit, ttl
        self.max_bytes = max_bytes
        self.timer = None
        self.closed = False
        atexit.register(self.close)

    def _remove(self, key):
        record = self.jobs.pop(key, None)
        if record and record["job"].get("owns_temp"):
            shutil.rmtree(record["job"]["temp_dir"], ignore_errors=True)

    def sweep(self):
        with self.lock:
            now = time.monotonic()
            for key, record in list(self.jobs.items()):
                if not record["busy"] and (record["discard"] or now - record["updated"] >= self.ttl):
                    self._remove(key)

    def _total_bytes(self):
        return sum(record.get("bytes", 0) for record in self.jobs.values())

    def _enforce_budget(self, keep=None):
        """Evict the oldest idle jobs until the retained sources fit the byte budget.

        The job just added (`keep`) is never evicted: making the review the user is
        looking at disappear is worse than briefly exceeding the budget with one job.
        """
        if not self.max_bytes:
            return
        while self._total_bytes() > self.max_bytes:
            available = [key for key, record in self.jobs.items()
                         if not record["busy"] and key != keep]
            if not available:
                break
            self._remove(min(available, key=lambda key: self.jobs[key]["updated"]))

    def _tick(self):
        self.sweep()
        with self.lock:
            self.timer = None
            self._schedule()

    def _schedule(self):
        if self.jobs and self.timer is None and not self.closed:
            self.timer = threading.Timer(60, self._tick)
            self.timer.daemon = True
            self.timer.start()

    def put(self, key, job):
        if not key:
            raise ValueError("Для ревью нужна сессия интерфейса.")
        with self.lock:
            self.sweep()
            if key in self.jobs and self.jobs[key]["busy"]:
                raise ValueError("Этот набор сейчас рендерится.")
            self._remove(key)
            while len(self.jobs) >= self.limit:
                available = [key for key, record in self.jobs.items() if not record["busy"]]
                if not available:
                    raise ValueError("Все наборы заняты рендером.")
                self._remove(min(available, key=lambda key: self.jobs[key]["updated"]))
            self.jobs[key] = dict(job=job, updated=time.monotonic(), busy=False, discard=False,
                                  bytes=job_bytes(job))
            self._schedule()
            self._enforce_budget(keep=key)

    def get(self, key):
        with self.lock:
            self.sweep()
            record = self.jobs.get(key)
            if not record or record["discard"]:
                raise ValueError("Набор не найден или истёк. Выполните отбор заново.")
            record["updated"] = time.monotonic()
            return record["job"]

    def mutate(self, key, change):
        """Read-modify-write under the store lock; refuses while a render holds the lease.

        Shift buttons are separate Gradio handlers with separate concurrency groups, so
        they can run at the same time as each other or as a render. Editing the shared
        clip list inside this lock keeps a shift from landing between the subtitle build
        and the FFmpeg call, where it would desync the rendered window from its captions.
        """
        with self.lock:
            self.sweep()
            record = self.jobs.get(key)
            if not record or record["discard"]:
                raise ValueError("Набор не найден или истёк. Выполните отбор заново.")
            if record["busy"]:
                raise ValueError("Этот набор сейчас рендерится. Дождитесь окончания.")
            record["updated"] = time.monotonic()
            return change(record["job"])

    def discard(self, key):
        with self.lock:
            record = self.jobs.get(key)
            if record and record["busy"]:
                record["discard"] = True
            else:
                self._remove(key)

    @contextmanager
    def lease(self, key):
        with self.lock:
            job = self.get(key)
            if self.jobs[key]["busy"]:
                raise ValueError("Этот набор уже рендерится.")
            self.jobs[key]["busy"] = True
        try:
            yield job
        finally:
            with self.lock:
                if key in self.jobs:
                    self.jobs[key]["busy"] = False
                    self.jobs[key]["updated"] = time.monotonic()
                self.sweep()

    def close(self):
        with self.lock:
            self.closed = True
            if self.timer:
                self.timer.cancel()
            for key in list(self.jobs):
                self.discard(key)
