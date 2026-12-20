"""Multimodal key frames for the LLM: three JPEG stills as base64 strings.

The LLM scoring stage can inspect what actually happens in a candidate clip, but
sending video is slow and expensive. Instead FFmpeg grabs one frame at 20 %, 50 %
and 80 % of the fragment, scales it down to a small width and encodes it as JPEG.
The result is a short list of base64 strings that fit the OpenAI-compatible
``image_url`` message format. Any failure degrades to an empty list: vision is an
optional bonus and must never break clip selection.
"""

import base64
import os
import subprocess

FRAME_FRACTIONS = (0.2, 0.5, 0.8)
FFMPEG_TIMEOUT_SECONDS = 30


def _ffmpeg_binary() -> str:
    """FFmpeg path used by the app: env override, bundled copy, then PATH."""
    explicit = os.environ.get("FFMPEG_BIN") or os.environ.get("FFMPEG_PATH")
    if explicit:
        return explicit
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local = os.path.join(project_root, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if os.path.isfile(local):
        return local
    return "ffmpeg"


def _jpeg_quality_value(quality: int) -> int:
    """Map a friendly 1..100 JPEG quality onto FFmpeg's 2..31 qscale."""
    try:
        quality = max(1, min(100, int(quality)))
    except (TypeError, ValueError):
        quality = 70
    return max(2, min(31, int(round((100 - quality) * 29.0 / 100.0)) + 2))


def _capture_frame(video_path: str, timestamp: float, max_width: int, quality: int,
                   ffmpeg_bin: str) -> bytes:
    command = [
        ffmpeg_bin,
        "-nostdin", "-nostats", "-hide_banner", "-loglevel", "error",
        "-ss", "%.3f" % max(0.0, float(timestamp)),
        "-i", video_path,
        "-frames:v", "1",
        "-vf", "scale=%d:-2" % max(1, int(max_width)),
        "-q:v", str(_jpeg_quality_value(quality)),
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "pipe:1",
    ]
    kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": FFMPEG_TIMEOUT_SECONDS,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    completed = subprocess.run(command, **kwargs)
    if completed.returncode != 0:
        return b""
    return completed.stdout or b""


def extract_candidate_frames_b64(video_path: str, start_t: float, end_t: float,
                                 max_width: int = 512, quality: int = 70) -> list[str]:
    """Return up to three base64-encoded JPEG frames from a candidate fragment.

    Frames are taken at 20 %, 50 % and 80 % of the fragment duration so the LLM
    sees the hook, the middle and the resolution. Empty input, a missing file,
    FFmpeg failure or an empty frame yields an empty list (never raises).
    """
    try:
        path = str(video_path or "").strip()
        if not path or not os.path.isfile(path):
            return []
        start = float(start_t)
        end = float(end_t)
        if end <= start:
            return []
        width = max(1, int(max_width))
        duration = end - start
        ffmpeg_bin = _ffmpeg_binary()
        frames = []
        for fraction in FRAME_FRACTIONS:
            timestamp = start + duration * fraction
            jpeg = _capture_frame(path, timestamp, width, quality, ffmpeg_bin)
            if not jpeg:
                return []
            frames.append(base64.b64encode(jpeg).decode("ascii"))
        return frames
    except Exception:
        return []
