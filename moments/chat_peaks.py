"""Collect Twitch chat activity (messages per second) for live stream chunks.

Twitch exposes an anonymous read-only IRC endpoint. While a farm chunk is being
recorded we join the channel as ``justinfan12345`` and count PRIVMSG lines per
second on the Python standard library socket stack in a daemon thread. The
resulting ``msgs_per_sec`` curve is passed to the scene scorer: a spike in chat
is a strong hint that something interesting just happened on stream.

Kick and YouTube do not offer this anonymous IRC endpoint here, so those
channels return an empty array without errors and without opening a socket.
"""

import re
import socket
import threading
import time
from urllib.parse import urlsplit

TWITCH_IRC_HOST = "irc.chat.twitch.tv"
TWITCH_IRC_PORT = 6667
ANON_NICK = "justinfan12345"
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_RECV_TIMEOUT = 0.5

_PRIVMSG_RE = re.compile(r"(?:^|\s)PRIVMSG\s+#[^\s]*", re.IGNORECASE)


def is_twitch_channel(channel) -> bool:
    """True for a Twitch channel URL or a plain channel name."""
    text = str(channel or "").strip()
    if not text:
        return False
    if "://" in text:
        try:
            host = (urlsplit(text).hostname or "").lower()
        except ValueError:
            return False
        return host == "twitch.tv" or host.endswith(".twitch.tv")
    # plain streamer names (including #name and twitch:name) are Twitch chat names
    return bool(twitch_channel_name(text))


def twitch_channel_name(channel) -> str:
    """Lower-case Twitch channel login from a URL, ``#name`` or plain name."""
    text = str(channel or "").strip()
    if not text:
        return ""
    if text.startswith("#"):
        return text[1:].strip().lower()
    if text.lower().startswith("twitch:"):
        text = text.split(":", 1)[1].strip().lstrip("#")
        return text.split("/")[0].strip().lower() if text else ""
    if "://" in text:
        try:
            parts = urlsplit(text)
        except ValueError:
            return ""
        host = (parts.hostname or "").lower()
        if host != "twitch.tv" and not host.endswith(".twitch.tv"):
            return ""
        segments = [segment for segment in parts.path.split("/") if segment]
        if not segments:
            return ""
        # Directory-like paths such as /directory or /videos are not channels.
        if segments[0].lower() in ("directory", "videos", "popout", "settings"):
            return ""
        return segments[0].strip().lower()
    return text.strip("/").split("/")[0].strip().lower()


def is_privmsg_line(line) -> bool:
    """True when an IRC line is a chat message (PRIVMSG), not PING/ROOMSTATE."""
    if isinstance(line, (bytes, bytearray)):
        text = bytes(line).decode("utf-8", "replace")
    else:
        text = str(line or "")
    return bool(_PRIVMSG_RE.search(text.strip()))


class TwitchChatCollector:
    """Background anonymous Twitch IRC reader counting PRIVMSG per second.

    ``msgs_per_sec[i]`` is the number of chat messages received during second
    ``i`` since ``start()``. Second zero is always present. The thread is a
    daemon and reconnects are intentionally not attempted: a dead chat socket
    must never hold up the recording pipeline.
    """

    def __init__(self, channel, host=TWITCH_IRC_HOST, port=TWITCH_IRC_PORT,
                 nick=ANON_NICK, stop_event=None, socket_factory=None, clock=None,
                 connect_timeout=DEFAULT_CONNECT_TIMEOUT):
        self.channel_name = twitch_channel_name(channel)
        self.supported = bool(self.channel_name)
        self.host = str(host or TWITCH_IRC_HOST)
        self.port = int(port or TWITCH_IRC_PORT)
        self.nick = str(nick or ANON_NICK)
        self.connect_timeout = float(connect_timeout)
        self._external_stop = stop_event
        self._stop = threading.Event()
        self._socket_factory = socket_factory or self._default_socket_factory
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._counts = []
        self._total = 0
        self._started_at = None
        self._thread = None
        self._socket = None
        self.connected = False
        self.error = ""
        self.sent = []

    @staticmethod
    def _default_socket_factory(address, timeout=None):
        return socket.create_connection(address, timeout=timeout)

    def _should_stop(self) -> bool:
        if self._stop.is_set():
            return True
        return bool(self._external_stop is not None and self._external_stop.is_set())

    def _ensure_started_at(self, now=None):
        if self._started_at is None:
            self._started_at = float(self._clock() if now is None else now)
        return self._started_at

    def record_message(self, timestamp=None):
        """Record one chat message at ``timestamp`` (defaults to the clock)."""
        now = float(self._clock() if timestamp is None else timestamp)
        with self._lock:
            started = self._ensure_started_at(now)
            offset = max(0.0, now - started)
            index = int(offset)
            if index >= len(self._counts):
                self._counts.extend([0.0] * (index + 1 - len(self._counts)))
            self._counts[index] += 1.0
            self._total += 1

    add_message = record_message

    @property
    def msgs_per_sec(self):
        with self._lock:
            return list(self._counts)

    def snapshot(self):
        return self.msgs_per_sec

    def start(self):
        """Start the daemon reader; no-op False for unsupported platforms."""
        if not self.supported:
            return False
        if self._thread is not None and self._thread.is_alive():
            return False
        with self._lock:
            if self._started_at is None:
                self._started_at = float(self._clock())
            if not self._counts:
                self._counts = [0.0]
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="BurmaldaTwitchChat", daemon=True)
        self._thread.start()
        return True

    def _open_socket(self):
        address = (self.host, self.port)
        try:
            return self._socket_factory(address, timeout=self.connect_timeout)
        except TypeError:
            return self._socket_factory(address)

    @staticmethod
    def _send_bytes(sock, data: bytes):
        sender = getattr(sock, "sendall", None) or getattr(sock, "send", None)
        if sender is not None:
            sender(data)

    def _send_line(self, sock, line: str):
        payload = (line.rstrip("\r\n") + "\r\n").encode("utf-8")
        self.sent.append(payload.decode("utf-8", "replace").strip())
        self._send_bytes(sock, payload)

    def _handle_line(self, sock, line: str):
        if not line:
            return
        if line.upper().startswith("PING"):
            payload = line[4:].strip() or ":tmi.twitch.tv"
            self._send_line(sock, "PONG " + payload)
            return
        if is_privmsg_line(line):
            self.record_message()

    def _run(self):
        sock = None
        try:
            sock = self._open_socket()
            self._socket = sock
            self.connected = True
            try:
                sock.settimeout(DEFAULT_RECV_TIMEOUT)
            except Exception:
                pass
            self._send_line(sock, "NICK " + self.nick)
            self._send_line(sock, "JOIN #" + self.channel_name)
            buffer = b""
            while not self._should_stop():
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                except OSError as error:
                    if not self._should_stop():
                        self.error = str(error)
                    break
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", "replace")
                buffer += chunk
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    line = raw.rstrip(b"\r").decode("utf-8", "replace").strip()
                    self._handle_line(sock, line)
            if buffer.strip() and not self._should_stop():
                self._handle_line(
                    sock, buffer.rstrip(b"\r").decode("utf-8", "replace").strip())
        except Exception as error:
            if not self._should_stop():
                self.error = str(error)
        finally:
            self.connected = False
            try:
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except Exception:
                        pass
                    sock.close()
            except Exception:
                pass

    def join(self, timeout=None):
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def stop(self, timeout=2.0):
        """Stop reading and return the collected ``msgs_per_sec`` list."""
        self._stop.set()
        sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        self.join(timeout=timeout)
        return self.msgs_per_sec

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc_info):
        self.stop()
        return False


# Common aliases used by callers and tests.
ChatCollector = TwitchChatCollector
TwitchChatMonitor = TwitchChatCollector


def start_chat_collector(channel, stop_event=None, **kwargs):
    """Start collecting chat activity; returns None for non-Twitch channels."""
    if not is_twitch_channel(channel):
        return None
    collector = TwitchChatCollector(channel, stop_event=stop_event, **kwargs)
    if not collector.start():
        return None
    return collector


def collect_twitch_chat(channel, duration=None, stop_event=None, **kwargs):
    """Convenience wrapper: collect for ``duration`` seconds and return the curve.

    For Kick/YouTube returns ``[]`` immediately. When ``duration`` is omitted (or
    zero) the collector is stopped right away when no stop event is supplied;
    callers that need continuous collection should use ``TwitchChatCollector``
    directly and stop it themselves.
    """
    if not is_twitch_channel(channel):
        return []
    collector = TwitchChatCollector(channel, stop_event=stop_event, **kwargs)
    if not collector.start():
        return []
    try:
        if duration is not None and float(duration) > 0:
            deadline = time.monotonic() + float(duration)
            while time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    break
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        elif stop_event is not None:
            while not stop_event.is_set():
                thread = collector._thread
                if thread is None or not thread.is_alive():
                    break
                time.sleep(0.05)
    finally:
        result = collector.stop()
    return result
