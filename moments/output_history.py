"""Local output inventory. Never trust paths from manifests or browser selections."""

import json
import math
import os
import stat
import tempfile
from datetime import datetime

LEGACY_RUN = "legacy"


def output_clip(root, relative):
    if not isinstance(relative, str) or not relative or os.path.isabs(relative):
        return None
    root = os.path.realpath(root)
    path = os.path.abspath(os.path.join(root, relative))
    try:
        if os.path.commonpath([root, path]) != root:
            return None
        # Reject symlinks in every component, not only the final file.
        current = path
        while current != root:
            if os.path.islink(current):
                return None
            current = os.path.dirname(current)
        if os.path.commonpath([root, os.path.realpath(path)]) != root:
            return None
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            return None
    except (OSError, ValueError):
        return None
    name = os.path.basename(path).lower()
    if not name.endswith(".mp4") or name.startswith(".") or ".partial." in name:
        return None
    return path


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clip_metadata(clip):
    result = {key: str(clip.get(key) or "")[:200]
              for key in ("title", "format", "mode", "profile")}
    # opaque id of the private render recipe; anything else would expose cache paths
    recipe = clip.get("recipe")
    result["recipe"] = recipe if isinstance(recipe, str) and len(recipe) == 32 \
        and all(ch in "0123456789abcdef" for ch in recipe) else ""
    for key in ("score", "start", "end", "duration", "index"):
        value = clip.get(key)
        result[key] = value if _finite(value) else None
    return result


def save_run(root, run_id, source, clips):
    """Atomic whitelist-only manifest, containing no credentials or full source path."""
    if not run_id or any(ch not in "0123456789abcdef_-" for ch in run_id):
        raise ValueError("Invalid run id")
    records = []
    for clip in clips:
        relative = os.path.relpath(clip["path"], root)
        if output_clip(root, relative):
            records.append(dict(_clip_metadata(clip), file=relative))
    if not records:
        return
    folder = os.path.join(root, ".history")
    os.makedirs(folder, exist_ok=True)
    if os.path.islink(folder):
        raise ValueError("History directory must not be a symlink")
    payload = dict(version=1, id=run_id, source=os.path.basename(source),
                   updated=datetime.now().isoformat(timespec="seconds"), clips=records)
    descriptor, temporary = tempfile.mkstemp(prefix="run_", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, os.path.join(folder, run_id + ".json"))
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def inventory(root):
    """Read metadata cheaply; legacy files require no FFmpeg probing."""
    root = os.path.realpath(root)
    records = []
    known = set()
    folder = os.path.join(root, ".history")
    if os.path.isdir(folder) and not os.path.islink(folder):
        for name in sorted(os.listdir(folder), reverse=True):
            path = os.path.join(folder, name)
            if not name.endswith(".json") or os.path.islink(path):
                continue
            try:
                if os.path.getsize(path) > 2 * 1024 * 1024:
                    continue
                with open(path, encoding="utf-8") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict) or data.get("version") != 1:
                    continue
                clips = data.get("clips")
                if not isinstance(clips, list):
                    continue
                for item in clips:
                    if not isinstance(item, dict):
                        continue
                    relative = item.get("file")
                    clip_path = output_clip(root, relative)
                    if clip_path is None or clip_path in known:
                        continue
                    known.add(clip_path)
                    records.append(dict(_clip_metadata(item), path=clip_path,
                                        relative=os.path.relpath(clip_path, root), run=name[:-5],
                                        source=str(data.get("source") or "")[:200],
                                        updated=str(data.get("updated") or "")[:40]))
            except (OSError, ValueError, TypeError):
                continue
    if os.path.isdir(root):
        for directory, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if not name.startswith(".")
                       and not os.path.islink(os.path.join(directory, name))]
            for name in sorted(files):
                relative = os.path.relpath(os.path.join(directory, name), root)
                path = output_clip(root, relative)
                if path is not None and path not in known:
                    records.append(dict(_clip_metadata({}), path=path, relative=relative,
                                        run=LEGACY_RUN, source="", updated=""))
    return records


def delete_clip(root, relative, confirmed=False):
    if not confirmed:
        return "⚠️ Подтвердите удаление выбранного клипа."
    path = output_clip(root, relative)
    if path is None:
        return "⚠️ Клип не найден или путь недопустим."
    try:
        os.remove(path)
    except OSError as error:
        return "⚠️ Не удалось удалить клип: " + str(error)
    sidecar = os.path.splitext(path)[0] + ".txt"
    try:
        if os.path.isfile(sidecar) or os.path.islink(sidecar):
            os.remove(sidecar)
    except OSError:
        pass
    # Stale manifest entries are ignored by inventory; never rewrite unrelated runs.
    return "🗑 Клип удалён: " + os.path.basename(path)
