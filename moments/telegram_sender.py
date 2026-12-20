"""Telegram Bot API helpers built on the standard library only.

Clips are uploaded with ``multipart/form-data`` to ``sendVideo``; a small
``sendMessage`` helper powers the UI test button.  Credentials may come from
the UI fields or fall back to ``TELEGRAM_BOT_TOKEN`` / ``TELEGRAM_CHAT_ID``
from the environment or the project ``.env`` file.
"""

import json
import mimetypes
import os
import uuid
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

CAPTION_LIMIT = 1024
MAX_UPLOAD_BYTES = 49.5 * 1024 * 1024
API_BASE = "https://api.telegram.org/bot"
REQUEST_TIMEOUT = 120
ENV_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def _read_dotenv_value(name, path=None):
    """Read one KEY=VALUE entry from a .env file without modifying os.environ."""
    env_path = path or ENV_FILE
    try:
        if not os.path.isfile(env_path):
            return ""
        with open(env_path, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                if key.startswith("export "):
                    key = key[7:].strip()
                if key != name:
                    continue
                return value.strip().strip('"').strip("'")
    except Exception:
        return ""
    return ""


def resolve_credentials(bot_token="", chat_id=""):
    """Explicit UI values win, then process environment, then the project .env."""
    token = str(bot_token or "").strip()
    chat = str(chat_id or "").strip()
    if not token:
        token = str(os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not chat:
        chat = str(os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token:
        token = _read_dotenv_value("TELEGRAM_BOT_TOKEN")
    if not chat:
        chat = _read_dotenv_value("TELEGRAM_CHAT_ID")
    return token, chat


def _api_url(token, method):
    """Build the Bot API endpoint; tolerate a pasted ``bot`` prefix."""
    clean = str(token or "").strip()
    if clean.startswith("bot"):
        clean = clean[3:]
    return "%s%s/%s" % (API_BASE, clean, method)


def _build_multipart(fields, files, boundary=None):
    """Encode form fields and file parts into a multipart/form-data body."""
    boundary = boundary or ("----BurmaldaCutter" + uuid.uuid4().hex)
    chunks = []
    for name, value in fields:
        chunks.append(("--%s\r\n" % boundary).encode("utf-8"))
        chunks.append(
            ('Content-Disposition: form-data; name="%s"\r\n\r\n' % name).encode("utf-8"))
        chunks.append(str(value if value is not None else "").encode("utf-8"))
        chunks.append(b"\r\n")
    for name, filename, content_type, content in files:
        safe_name = str(filename or "file").replace('"', "_").replace("\r", "").replace("\n", "")
        chunks.append(("--%s\r\n" % boundary).encode("utf-8"))
        chunks.append(
            ('Content-Disposition: form-data; name="%s"; filename="%s"\r\n'
             % (name, safe_name)).encode("utf-8"))
        chunks.append(("Content-Type: %s\r\n\r\n" % content_type).encode("utf-8"))
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(("--%s--\r\n" % boundary).encode("utf-8"))
    return b"".join(chunks), boundary


def _perform_request(request):
    """Run urlopen and decode Telegram's JSON answer; never raises."""
    try:
        response = urlrequest.urlopen(request, timeout=REQUEST_TIMEOUT)
        try:
            raw = response.read()
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    except urlerror.HTTPError as error:
        raw = b""
        try:
            raw = error.read()
        except Exception:
            pass
        description = _telegram_error_description(raw) or str(error)
        return None, "⚠️ Telegram вернул ошибку: " + description
    except (urlerror.URLError, OSError, ValueError) as error:
        return None, "⚠️ Ошибка сети Telegram: " + str(error)
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw or "")
    try:
        payload = json.loads(text) if text.strip() else {}
    except ValueError:
        return None, "⚠️ Telegram вернул некорректный ответ."
    if not isinstance(payload, dict):
        return None, "⚠️ Telegram вернул некорректный ответ."
    return payload, ""


def _telegram_error_description(raw):
    try:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw or "")
        payload = json.loads(text) if text.strip() else {}
        return str(payload.get("description") or "")
    except Exception:
        return ""


def send_clip_to_telegram(video_path: str, caption: str, bot_token: str, chat_id: str):
    """Send a rendered MP4 with its post caption; returns (ok, readable status)."""
    token, chat = resolve_credentials(bot_token, chat_id)
    if not token or not chat:
        return (False,
                "⚠️ Telegram не настроен: укажите токен бота и Chat ID "
                "(или TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID в .env).")
    path = str(video_path or "").strip()
    if not path:
        return False, "⚠️ Не указан путь к файлу клипа."
    try:
        size = os.path.getsize(path)
    except OSError:
        size = None
    if size is None:
        return False, "⚠️ Файл клипа не найден: %s" % (os.path.basename(path) or path)
    if size > MAX_UPLOAD_BYTES:
        return (False,
                "⚠️ Клип весит %.1f МБ — больше лимита Telegram (49.5 МБ / 50 МБ). "
                "Отправка пропущена: %s"
                % (size / (1024.0 * 1024.0), os.path.basename(path)))
    trimmed_caption = str(caption or "")[:CAPTION_LIMIT]
    try:
        with open(path, "rb") as handle:
            video_bytes = handle.read()
    except OSError as error:
        return False, "⚠️ Не удалось прочитать клип: %s" % error
    content_type = mimetypes.guess_type(path)[0] or "video/mp4"
    body, boundary = _build_multipart(
        fields=[("chat_id", chat), ("caption", trimmed_caption)],
        files=[("video", os.path.basename(path), content_type, video_bytes)],
    )
    request = urlrequest.Request(
        _api_url(token, "sendVideo"),
        data=body,
        headers={
            "Content-Type": "multipart/form-data; boundary=%s" % boundary,
            "Content-Length": str(len(body)),
        },
        method="POST",
    )
    payload, failure = _perform_request(request)
    if failure:
        return False, failure
    if payload.get("ok"):
        return True, "📨 Клип отправлен в Telegram."
    description = str(payload.get("description") or "неизвестная ошибка")
    return False, "⚠️ Telegram отклонил отправку: " + description


def send_text_message(text: str, bot_token: str, chat_id: str):
    """Send a plain text message via sendMessage; used by the UI test button."""
    token, chat = resolve_credentials(bot_token, chat_id)
    if not token or not chat:
        return (False,
                "⚠️ Telegram не настроен: укажите токен бота и Chat ID "
                "(или TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID в .env).")
    message = str(text or "")[:4096]
    data = urlparse.urlencode({"chat_id": chat, "text": message}).encode("utf-8")
    request = urlrequest.Request(
        _api_url(token, "sendMessage"),
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
        method="POST",
    )
    payload, failure = _perform_request(request)
    if failure:
        return False, failure
    if payload.get("ok"):
        return True, "✅ Тестовое сообщение отправлено в Telegram."
    description = str(payload.get("description") or "неизвестная ошибка")
    return False, "⚠️ Telegram отклонил сообщение: " + description
