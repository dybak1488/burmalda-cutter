"""Channel monitor ("farm") for BurmaldaCutter.

Watches streamer channels on Twitch / YouTube / Kick, detects when a channel goes live
and emits a single event per stream. The app layer downloads the live fragment and feeds
it to the existing clipping pipeline, so this module stays small, network-light and easy
to test without real network calls.
"""

import json
import os
import re
import threading
import time
from urllib.parse import urlsplit

try:  # the UI reports a clear message instead of failing to import
    import yt_dlp
except ImportError:  # pragma: no cover - exercised only without yt-dlp
    yt_dlp = None

MAX_URL_LENGTH = 2048
STATE_VERSION = 1
DEFAULT_POLL_INTERVAL = 60.0
MIN_POLL_INTERVAL = 10.0
MAX_POLL_INTERVAL = 3600.0
MAX_PROCESSED_STREAMS = 500
MAX_EVENTS = 200
# Live stream chunk length for continuous clipping: 10 minutes per chunk keeps
# downloads and pipeline runs short while the rest of the broadcast stays live.
DEFAULT_STREAM_CHUNK_SECONDS = 600.0
CHANNEL_SPLIT_RE = re.compile(r"[\s,;]+")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ChannelError(ValueError):
    """Raised when a channel URL cannot be watched."""


def normalize_channel_url(url):
    """Validate a channel URL; keeps the original text, only trims outer whitespace."""
    text = str(url or "").strip()
    if not text:
        raise ChannelError("Укажите ссылку на канал.")
    if len(text) > MAX_URL_LENGTH:
        raise ChannelError("Ссылка слишком длинная.")
    if any(ch.isspace() or ord(ch) < 32 for ch in text):
        raise ChannelError("Ссылка не должна содержать пробелов и служебных символов.")
    parts = urlsplit(text)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ChannelError("Поддерживаются только ссылки http:// или https://.")
    if not (parts.hostname or "").strip():
        raise ChannelError("В ссылке нет имени сайта.")
    return text


def channel_platform(url):
    """Platform name for a channel URL: twitch / youtube / kick / other."""
    try:
        host = (urlsplit(str(url or "").strip()).hostname or "").lower()
    except ValueError:
        host = ""
    if not host:
        return "other"
    if host == "twitch.tv" or host.endswith(".twitch.tv"):
        return "twitch"
    if host == "youtu.be" or host == "youtube.com" or host.endswith(".youtube.com"):
        return "youtube"
    if host == "kick.com" or host.endswith(".kick.com"):
        return "kick"
    return "other"


def live_url(url):
    """URL yt-dlp should probe/download for the channel's current live stream.

    YouTube channel pages need the /live suffix: extracting the whole channel would page
    through every video instead of looking at the active broadcast. Direct video URLs are
    returned untouched.
    """
    text = normalize_channel_url(url)
    if channel_platform(text) != "youtube":
        return text
    parts = urlsplit(text)
    path = parts.path.rstrip("/")
    lowered = path.lower()
    if (lowered == "/live" or lowered.endswith("/live")
            or lowered.startswith("/live/")
            or lowered.startswith("/watch")
            or lowered.startswith("/shorts/")
            or lowered.startswith("/embed/")):
        return text
    if path in ("", "/") or path.startswith(("/@", "/channel/", "/c/", "/user/")):
        base = "%s://%s%s" % (parts.scheme, parts.netloc, path)
        return base + "/live"
    return text


def parse_channels(text):
    """Parse a textarea (or list) of channel URLs into a deduplicated ordered list."""
    if isinstance(text, (list, tuple)):
        lines = [str(item) for item in text]
    else:
        lines = str(text or "").splitlines()
    result, seen = [], set()
    for lineno, raw in enumerate(lines, 1):
        line = str(raw or "").strip()
        if not line or line.startswith("#"):
            continue
        for chunk in CHANNEL_SPLIT_RE.split(line):
            if not chunk:
                continue
            if chunk.startswith("#"):
                break
            try:
                url = normalize_channel_url(chunk)
            except ChannelError as error:
                raise ChannelError("Строка %d: %s" % (lineno, error)) from error
            if url not in seen:
                seen.add(url)
                result.append(url)
    return result


def parse_live_info(info):
    """Normalize yt-dlp info dict into the small live-status record used by the farm."""
    result = {
        "is_live": False,
        "live_status": "",
        "stream_id": "",
        "title": "",
        "uploader": "",
        "webpage_url": "",
        "duration": None,
    }
    if not isinstance(info, dict):
        return result
    live_status = str(info.get("live_status") or "").strip().lower()
    result["live_status"] = live_status
    result["is_live"] = bool(info.get("is_live")) or live_status in (
        "is_live", "live", "live_stream")
    result["stream_id"] = str(
        info.get("stream_id") or info.get("id") or info.get("display_id") or "").strip()
    result["title"] = " ".join(str(info.get("title") or "").split())[:200]
    result["uploader"] = " ".join(str(info.get("uploader") or info.get("channel") or "").split())[:120]
    result["webpage_url"] = str(info.get("webpage_url") or info.get("url") or "").strip()
    duration = info.get("duration")
    if duration is not None:
        try:
            value = float(duration)
        except (TypeError, ValueError):
            value = None
        if value is not None and value >= 0:
            result["duration"] = value
    return result


def check_channel_live(url, yt_dlp_module=None, timeout=30):
    """Ask yt-dlp whether the channel is live right now.

    Raises on network/extractor errors; FarmMonitor catches them per channel.
    """
    url = normalize_channel_url(url)
    module = yt_dlp_module if yt_dlp_module is not None else yt_dlp
    if module is None:
        raise RuntimeError("yt-dlp не установлен. Выполните: pip install yt-dlp")
    target = live_url(url)
    options = {
        "quiet": True,
        "no_warnings": True,
        "no_color": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": timeout,
    }
    with module.YoutubeDL(options) as ydl:
        info = ydl.extract_info(target, download=False)
    if isinstance(info, dict) and info.get("entries") is not None:
        entries = [entry for entry in (info.get("entries") or []) if isinstance(entry, dict)]
        for entry in entries:
            parsed = parse_live_info(entry)
            if parsed["is_live"]:
                if not parsed["webpage_url"]:
                    parsed["webpage_url"] = target
                return parsed
        if entries:
            return parse_live_info(entries[0])
        return parse_live_info({})
    parsed = parse_live_info(info)
    if parsed["is_live"] and not parsed["webpage_url"]:
        parsed["webpage_url"] = target
    return parsed


def _stream_key(channel_url, stream_id):
    return "%s|%s" % (str(channel_url or "").strip(), str(stream_id or "").strip())


class FarmState:
    """Persistent state: which streams were already handled and last channel statuses."""

    def __init__(self, path=None):
        self.path = path
        self._lock = threading.RLock()
        self._processed = []
        self._processed_set = set()
        self._channels = {}
        if path:
            self.load()

    def load(self):
        if not self.path or not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        with self._lock:
            processed = data.get("processed")
            if isinstance(processed, list):
                items = [str(item) for item in processed if isinstance(item, (str, int))]
            elif isinstance(processed, dict):
                items = [str(item) for item in processed.keys()]
            else:
                items = []
            self._processed = items[-MAX_PROCESSED_STREAMS:]
            self._processed_set = set(self._processed)
            channels = data.get("channels")
            if isinstance(channels, dict):
                self._channels = {
                    str(key): dict(value)
                    for key, value in channels.items() if isinstance(value, dict)
                }

    def save(self):
        if not self.path:
            return
        with self._lock:
            payload = {
                "version": STATE_VERSION,
                "processed": list(self._processed),
                "channels": {key: dict(value) for key, value in self._channels.items()},
            }
        temp_path = None
        try:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            temp_path = "%s.%s.tmp" % (self.path, os.getpid())
            with open(temp_path, "w", encoding="utf-8", errors="replace") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(temp_path, self.path)
        except OSError:
            if temp_path:
                try:
                    if os.path.isfile(temp_path):
                        os.remove(temp_path)
                except OSError:
                    pass

    def is_processed(self, channel_url, stream_id):
        key = _stream_key(channel_url, stream_id)
        with self._lock:
            return key in self._processed_set

    def mark_processed(self, channel_url, stream_id):
        key = _stream_key(channel_url, stream_id)
        with self._lock:
            if key in self._processed_set:
                return False
            self._processed.append(key)
            self._processed_set.add(key)
            while len(self._processed) > MAX_PROCESSED_STREAMS:
                old = self._processed.pop(0)
                self._processed_set.discard(old)
            return True

    def unmark_processed(self, channel_url, stream_id):
        key = _stream_key(channel_url, stream_id)
        with self._lock:
            if key not in self._processed_set:
                return False
            self._processed_set.discard(key)
            try:
                self._processed.remove(key)
            except ValueError:
                pass
            return True

    def update_channel(self, channel_url, **fields):
        url = str(channel_url or "").strip()
        with self._lock:
            record = dict(self._channels.get(url, {}))
            record.update(fields)
            record["checked_at"] = time.time()
            self._channels[url] = record
            return dict(record)

    def channel(self, channel_url):
        with self._lock:
            record = self._channels.get(str(channel_url or "").strip())
            return dict(record) if isinstance(record, dict) else {}

    def processed_count(self):
        with self._lock:
            return len(self._processed)

    def snapshot(self):
        with self._lock:
            return {
                "processed": list(self._processed),
                "channels": {key: dict(value) for key, value in self._channels.items()},
            }


class FarmMonitor:
    """Background poller: checks channels on an interval and calls `on_live` once per stream."""

    def __init__(self, channels, interval=DEFAULT_POLL_INTERVAL, state=None, on_live=None,
                 on_log=None, checker=None, state_path=None, poll_immediately=True,
                 stream_chunks=False):
        if isinstance(channels, str):
            channels = parse_channels(channels)
        else:
            normalized = []
            for channel in channels or []:
                url = normalize_channel_url(channel)
                if url not in normalized:
                    normalized.append(url)
            channels = normalized
        self.channels = list(channels)
        try:
            interval = float(interval)
        except (TypeError, ValueError):
            interval = DEFAULT_POLL_INTERVAL
        self.interval = max(MIN_POLL_INTERVAL, min(MAX_POLL_INTERVAL, interval))
        self.state = state if state is not None else FarmState(state_path)
        self.on_live = on_live
        self.on_log = on_log
        self._checker = checker or check_channel_live
        self.poll_immediately = bool(poll_immediately)
        self.stream_chunks = bool(stream_chunks)
        self._active_streams = {}
        self._stream_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.events = []

    def log(self, message):
        if self.on_log is not None:
            try:
                self.on_log(ANSI_ESCAPE_RE.sub("", str(message)))
            except Exception:
                pass

    def is_running(self):
        thread = self._thread
        return bool(thread is not None and thread.is_alive() and not self._stop.is_set())

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name="BurmaldaFarmMonitor", daemon=True)
            self._thread.start()
            return True

    def stop(self, timeout=5.0):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        return not (thread is not None and thread.is_alive())

    def _run(self):
        try:
            if self.poll_immediately:
                self.poll_once()
            while not self._stop.is_set():
                if self._stop.wait(self.interval):
                    break
                self.poll_once()
        except Exception as error:  # a dead monitor thread is worse than a logged error
            self.log("Мониторинг остановлен из-за ошибки: %s" % error)
        finally:
            try:
                self.state.save()
            except Exception:
                pass

    def active_stream(self, channel):
        """Stream id currently being processed chunk-by-chunk for this channel."""
        with self._stream_lock:
            return self._active_streams.get(channel)

    def release_stream(self, channel, stream_id=None):
        """Forget an active chunk stream without marking it processed (retry possible)."""
        with self._stream_lock:
            current = self._active_streams.get(channel)
            if current is not None and (stream_id is None or current == stream_id):
                self._active_streams.pop(channel, None)
                return True
            return False

    def mark_stream_finished(self, channel, stream_id=None):
        """Mark a chunked live stream as fully handled once the broadcast is over."""
        with self._stream_lock:
            active = self._active_streams.pop(channel, None)
        target_id = str(stream_id or active or "").strip()
        if not target_id:
            return False
        self.state.mark_processed(channel, target_id)
        try:
            self.state.save()
        except Exception:
            pass
        self.log("📴 Эфир завершён: %s" % channel)
        return True

    def poll_once(self):
        """Check every channel once; returns events discovered in this pass."""
        events = []
        for channel in list(self.channels):
            if self._stop.is_set():
                break
            try:
                info = self._checker(channel)
            except Exception as error:
                self.log("Ошибка проверки %s: %s" % (channel, error))
                self.state.update_channel(channel, status="error", error=str(error))
                continue
            parsed = parse_live_info(info)
            if not parsed["stream_id"]:
                parsed["stream_id"] = "live"
            if parsed["webpage_url"] == "" and parsed["is_live"]:
                parsed["webpage_url"] = live_url(channel)
            if parsed["is_live"]:
                self.state.update_channel(
                    channel, status="live", stream_id=parsed["stream_id"],
                    title=parsed["title"], error="")
            else:
                self.state.update_channel(
                    channel, status="offline", stream_id=parsed["stream_id"],
                    title=parsed["title"], error="")
                # In streaming mode the whole broadcast is only marked processed after
                # it goes offline; individual chunks keep the stream active meanwhile.
                if self.stream_chunks:
                    active = self.active_stream(channel)
                    if active is not None:
                        self.release_stream(channel, active)
                        self.state.mark_processed(channel, active)
                        self.log("📴 Эфир завершён: %s" % channel)
                continue
            if self.stream_chunks:
                active = self.active_stream(channel)
                if active == parsed["stream_id"]:
                    continue              # already being processed in chunks
                if active is not None:
                    # a new stream id replaced the previous one on the same channel
                    self.release_stream(channel, active)
                    self.state.mark_processed(channel, active)
            if self.state.is_processed(channel, parsed["stream_id"]):
                continue
            event = {"channel": channel, "platform": channel_platform(channel)}
            event.update(parsed)
            events.append(event)
            self.events.append(event)
            if len(self.events) > MAX_EVENTS:
                del self.events[:-MAX_EVENTS]
            accepted = True
            if self.on_live is not None:
                try:
                    result = self.on_live(channel, dict(parsed))
                    if result is False:
                        accepted = False
                except Exception as error:
                    accepted = False
                    self.log("Не удалось обработать эфир %s: %s" % (channel, error))
            if accepted:
                if self.stream_chunks:
                    with self._stream_lock:
                        self._active_streams[channel] = parsed["stream_id"]
                    self.log("🔁 Эфир в потоковой нарезке: %s — %s"
                             % (channel, parsed["title"] or parsed["stream_id"]))
                else:
                    self.state.mark_processed(channel, parsed["stream_id"])
                    self.log("Обнаружен эфир: %s — %s"
                             % (channel, parsed["title"] or parsed["stream_id"]))
        try:
            self.state.save()
        except Exception:
            pass
        return events
