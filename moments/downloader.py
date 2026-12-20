"""Download video / stream VODs (YouTube, Twitch, Kick, ...) with yt-dlp.

The public entry point is `download_media`, which validates the URL, asks
yt-dlp for the best MP4 within the requested height, reuses an already
downloaded file and honours a caller-provided stop event.
"""

import glob
import os
from urllib.parse import parse_qs, urlsplit

try:  # the UI reports a clear message instead of failing to import
    import yt_dlp
except ImportError:  # pragma: no cover - exercised only without yt-dlp
    yt_dlp = None

MAX_URL_LENGTH = 2048
QUALITY_HEIGHTS = {"1080p": 1080, "720p": 720}
VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov")


class DownloadCancelled(Exception):
    """Raised when the caller's stop event fires before or during a download."""


def validate_url(url):
    """Only plain http(s) page URLs reach yt-dlp; no shell-ish or blank input."""
    text = str(url or "").strip()
    if not text:
        raise ValueError("Укажите ссылку на видео.")
    if len(text) > MAX_URL_LENGTH:
        raise ValueError("Ссылка слишком длинная.")
    if any(ch.isspace() or ord(ch) < 32 for ch in text):
        raise ValueError("Ссылка не должна содержать пробелов и служебных символов.")
    parts = urlsplit(text)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError("Поддерживаются только ссылки http:// или https://.")
    return text


def format_selector(quality):
    """yt-dlp format string: MP4 video + m4a audio, capped at the chosen height."""
    height = QUALITY_HEIGHTS.get(quality)
    if height is None:
        raise ValueError("Качество должно быть «1080p» или «720p».")
    return ("bv*[height<=%d][ext=mp4]+ba[ext=m4a]/b[height<=%d][ext=mp4]/b"
            % (height, height))


def _cached_file(output_dir, video_id):
    """An already downloaded, non-empty video for this ID, if present."""
    if not video_id:
        return None
    pattern = os.path.join(glob.escape(output_dir), glob.escape(video_id) + ".*")
    for path in sorted(glob.glob(pattern)):
        if not path.lower().endswith(VIDEO_EXTENSIONS):
            continue
        try:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return os.path.abspath(path)
        except OSError:
            continue
    return None


def _usable_file(path):
    if not path:
        return None
    try:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return os.path.abspath(path)
    except OSError:
        pass
    return None


def _url_id_hints(url):
    """Best-effort video ids from a URL so an existing download is reused without a network call."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    path_parts = [part for part in parts.path.split("/") if part]
    hints = []
    query = parse_qs(parts.query)
    hints.extend(query.get("v") or ())
    if host.endswith("youtu.be") and path_parts:
        hints.append(path_parts[0])
    if path_parts:
        hints.append(path_parts[-1])
        if host.endswith("twitch.tv") and len(path_parts) >= 2 and path_parts[-2] == "videos":
            hints.append("v" + path_parts[-1])
    seen = set()
    for hint in hints:
        hint = str(hint or "").strip()
        if hint and len(hint) <= 128 and hint not in seen and "/" not in hint and "\\" not in hint:
            seen.add(hint)
            yield hint


def _cached_file_from_url(output_dir, url):
    for video_id in _url_id_hints(url):
        cached = _cached_file(output_dir, video_id)
        if cached is not None:
            return cached
    return None


def _is_incomplete_download(path):
    lower = os.path.basename(str(path or "")).lower()
    return (lower.endswith(".part") or lower.endswith(".ytdl")
            or ".part-frag" in lower)


def _incomplete_temp_files(output_dir):
    result = set()
    try:
        with os.scandir(output_dir) as entries:
            for entry in entries:
                if entry.is_file(follow_symlinks=False) and _is_incomplete_download(entry.name):
                    result.add(os.path.abspath(entry.path))
    except OSError:
        pass
    return result


def _cleanup_temp_files(output_dir, before, observed):
    candidates = set(observed)
    candidates.update(_incomplete_temp_files(output_dir) - set(before))
    for path in candidates:
        try:
            if os.path.isfile(path) and not os.path.islink(path):
                os.remove(path)
        except OSError:
            pass


def _make_hook(progress_cb, stop_event, temp_files=None):
    def hook(status):
        if temp_files is not None and isinstance(status, dict):
            for key in ("tmpfilename", "filename"):
                value = status.get(key)
                if isinstance(value, str) and _is_incomplete_download(value):
                    temp_files.add(os.path.abspath(value))
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelled("Загрузка отменена.")
        if progress_cb is not None:
            try:
                progress_cb(status)
            except Exception:  # a UI callback must never abort the download
                pass
    return hook


def _make_postprocessor_hook(progress_cb, stop_event):
    def hook(status):
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelled("Загрузка отменена.")
        if progress_cb is not None:
            payload = dict(status) if isinstance(status, dict) else {}
            payload["status"] = "postprocessing"
            try:
                progress_cb(payload)
            except Exception:
                pass
    return hook


def _notify_cached(progress_cb, path):
    if progress_cb is not None:
        try:
            progress_cb({"status": "cached", "filename": path})
        except Exception:
            pass


def _friendly_error(message):
    """Translate yt-dlp's English errors into actionable Russian text."""
    text = str(message or "").strip()
    lowered = text.lower()
    if any(marker in lowered for marker in ("private video", "sign in", "log in",
                                            "members-only", "requires authentication",
                                            "age-restricted")):
        return "Видео приватное, возрастное или требует входа в аккаунт."
    if any(marker in lowered for marker in ("not available in your country", "blocked",
                                            "geo restricted", "proxy", "vpn")):
        return "Видео недоступно из вашего региона — нужен прокси/VPN."
    if any(marker in lowered for marker in ("unsupported url", "no suitable",
                                            "is not a valid url")):
        return "Ссылка не распознана: укажите страницу видео или VOD стрима."
    return "Не удалось скачать видео: " + (text or "неизвестная ошибка")


def download_media(url, output_dir, quality="1080p", ffmpeg_bin=None,
                   progress_cb=None, stop_event=None, capture_seconds=None,
                   reuse_cached=True):
    """Download `url` into `output_dir` and return the absolute path of the video.

    `capture_seconds` limits a live stream capture to a single time range (yt-dlp's
    download_ranges), which lets the farm grab a finite fragment of an ongoing broadcast.
    `reuse_cached=False` skips the id-based cache lookup, so a new live stream on the same
    channel URL is never replaced by an older download.

    Raises DownloadCancelled when `stop_event` is set, ValueError for bad input
    and RuntimeError with a readable message for yt-dlp failures.
    """
    if yt_dlp is None:
        raise RuntimeError("yt-dlp не установлен. Выполните: pip install yt-dlp")
    url = validate_url(url)
    selector = format_selector(quality)
    if stop_event is not None and stop_event.is_set():
        raise DownloadCancelled("Загрузка отменена.")

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    options = {
        "format": selector,
        "outtmpl": os.path.join(output_dir, "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        "concurrent_fragment_downloads": 8,
        "http_chunk_size": 10485760,
    }
    observed_temp = set()
    options["progress_hooks"] = [_make_hook(progress_cb, stop_event, observed_temp)]
    options["postprocessor_hooks"] = [_make_postprocessor_hook(progress_cb, stop_event)]
    if ffmpeg_bin and (os.path.isabs(ffmpeg_bin) or os.path.isfile(ffmpeg_bin)):
        # without a local ffmpeg yt-dlp cannot merge separate video and audio;
        # a bare "ffmpeg" is left to PATH resolution instead of a fake path
        options["ffmpeg_location"] = ffmpeg_bin

    if capture_seconds is not None:
        try:
            limit = float(capture_seconds)
        except (TypeError, ValueError):
            limit = 0.0
        if limit > 0:
            options["download_ranges"] = (
                lambda info, ydl, end=limit: [{"start_time": 0.0, "end_time": end}])

    before_temp = _incomplete_temp_files(output_dir)
    prepared = None
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            cached = _cached_file_from_url(output_dir, url) if reuse_cached else None
            if cached is not None:
                _notify_cached(progress_cb, cached)
                return cached
            if stop_event is not None and stop_event.is_set():
                raise DownloadCancelled("Загрузка отменена.")
            info = ydl.extract_info(url, download=True) or {}
            video_id = str(info.get("id") or "")
            cached = _cached_file(output_dir, video_id)
            if cached is not None:
                return cached
            if hasattr(ydl, "prepare_filename"):
                prepared = ydl.prepare_filename(info)
    except DownloadCancelled:
        _cleanup_temp_files(output_dir, before_temp, observed_temp)
        raise
    except Exception as error:
        _cleanup_temp_files(output_dir, before_temp, observed_temp)
        raise RuntimeError(_friendly_error(error)) from error

    usable = _usable_file(prepared)
    if usable is not None:
        return usable
    raise RuntimeError("Загрузка завершилась, но видеофайл не найден в папке загрузок.")
