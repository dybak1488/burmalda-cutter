"""Partner midroll insertion: pause the main clip, play the ad in the middle.

The rendered clip is split at ``min(duration * 0.5, 38.0)`` seconds, the partner
video is placed between the two halves on a black canvas with its native audio
(resampled to 48 kHz stereo and loudness-normalised), and the main clip resumes
afterwards. The midroll is never accelerated or stretched.
"""

import math
import os
import re
import subprocess

MIDROLL_SPLIT_RATIO = 0.5
MIDROLL_MAX_SPLIT_SECONDS = 38.0
MIDROLL_MIN_WIDTH_RATIO = 0.85
MIDROLL_AUDIO_RATE = 48000
MIDROLL_LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def midroll_split_time(clip_duration: float) -> float:
    """Insertion point in seconds: the midpoint, but never later than 38 s."""
    try:
        duration = max(0.0, float(clip_duration or 0.0))
    except (TypeError, ValueError):
        duration = 0.0
    return min(duration * MIDROLL_SPLIT_RATIO, MIDROLL_MAX_SPLIT_SECONDS)


def midroll_min_width(target_w: int) -> int:
    """Smallest allowed midroll width: 85 % of the canvas, rounded up to even."""
    width = max(2, int(target_w))
    wanted = int(math.ceil(width * MIDROLL_MIN_WIDTH_RATIO))
    if wanted % 2:
        wanted += 1
    return min(width, max(2, wanted))


def probe_duration(path: str, ffmpeg_bin: str = "ffmpeg"):
    """Container duration in seconds parsed from FFmpeg diagnostics, or None."""
    try:
        result = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-i", str(path)],
            capture_output=True, timeout=60)
        text = (result.stderr or b"").decode("utf-8", "replace")
    except Exception:
        return None
    match = _DURATION_RE.search(text)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def build_midroll_filter(target_w: int, target_h: int, clip_duration: float,
                         split_time: float = None,
                         main_has_audio: bool = True,
                         midroll_has_audio: bool = True,
                         midroll_duration: float = None) -> str:
    """FFmpeg filter_complex: main A + midroll + main B, video and audio."""
    target_w = max(2, int(target_w))
    target_h = max(2, int(target_h))
    try:
        duration = max(0.0, float(clip_duration or 0.0))
    except (TypeError, ValueError):
        duration = 0.0
    if split_time is None:
        split = midroll_split_time(duration)
    else:
        split = max(0.0, min(float(split_time), duration))
    tail = max(0.0, duration - split)
    min_w = midroll_min_width(target_w)
    audio_fmt = ("aresample=%d,aformat=sample_fmts=fltp:channel_layouts=stereo"
                 % MIDROLL_AUDIO_RATE)

    chains = [
        "[0:v]split=2[vmain0][vmain1]",
        f"[vmain0]trim=start=0:end={split:.3f},setpts=PTS-STARTPTS,setsar=1[va]",
        f"[vmain1]trim=start={split:.3f},setpts=PTS-STARTPTS,setsar=1[vb]",
    ]
    if main_has_audio:
        chains += [
            "[0:a]asplit=2[amain0][amain1]",
            f"[amain0]{audio_fmt},atrim=start=0:end={split:.3f},"
            f"asetpts=PTS-STARTPTS[aa]",
            f"[amain1]{audio_fmt},atrim=start={split:.3f},"
            f"asetpts=PTS-STARTPTS[ab]",
        ]
    else:
        chains += [
            f"anullsrc=r={MIDROLL_AUDIO_RATE}:cl=stereo,"
            f"atrim=start=0:end={split:.3f},asetpts=PTS-STARTPTS[aa]",
            f"anullsrc=r={MIDROLL_AUDIO_RATE}:cl=stereo,"
            f"atrim=start=0:end={tail:.3f},asetpts=PTS-STARTPTS[ab]",
        ]

    # No distortion: scale inside the canvas preserving aspect ratio, then only
    # raise the width to 85 % if a very tall video ended up narrower. Centre the
    # picture on a black canvas so platform UI does not cover the integration.
    chains.append(
        f"[1:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"scale=w='max(iw,{min_w})':h=-2:flags=lanczos,"
        f"crop=w='min(iw,{target_w})':h='min(ih,{target_h})':"
        f"x='(iw-ow)/2':y='(ih-oh)/2',"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"format=yuv420p,setsar=1,setpts=PTS-STARTPTS[vm]"
    )
    if midroll_has_audio:
        chains.append(
            f"[1:a]{audio_fmt},{MIDROLL_LOUDNORM},"
            f"aresample={MIDROLL_AUDIO_RATE},aformat=sample_fmts=fltp:"
            f"channel_layouts=stereo,asetpts=PTS-STARTPTS[am]"
        )
    else:
        try:
            ad_seconds = max(0.001, float(midroll_duration or 0.0))
        except (TypeError, ValueError):
            ad_seconds = 0.001
        chains.append(
            f"anullsrc=r={MIDROLL_AUDIO_RATE}:cl=stereo,"
            f"atrim=start=0:end={ad_seconds:.3f},asetpts=PTS-STARTPTS[am]"
        )
    chains.append("[va][aa][vm][am][vb][ab]concat=n=3:v=1:a=1[vout][aout]")
    return ";".join(chains)


def build_midroll_command(main_path: str, midroll_path: str, output_path: str,
                          target_w: int = 1080, target_h: int = 1920,
                          clip_duration: float = 0.0, split_time: float = None,
                          main_has_audio: bool = True,
                          midroll_has_audio: bool = True,
                          midroll_duration: float = None,
                          ffmpeg_bin: str = "ffmpeg") -> list:
    """FFmpeg command inserting the full midroll between the two main halves."""
    filter_complex = build_midroll_filter(
        target_w, target_h, clip_duration, split_time=split_time,
        main_has_audio=main_has_audio, midroll_has_audio=midroll_has_audio,
        midroll_duration=midroll_duration)
    return [
        ffmpeg_bin, "-y",
        "-i", str(main_path),
        "-i", str(midroll_path),
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(MIDROLL_AUDIO_RATE), "-ac", "2",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output_path),
    ]


def insert_midroll(main_path: str, midroll_path: str, output_path: str,
                   target_w: int = 1080, target_h: int = 1920,
                   clip_duration: float = None, split_time: float = None,
                   main_has_audio: bool = True,
                   midroll_has_audio: bool = True,
                   midroll_duration: float = None,
                   ffmpeg_bin: str = "ffmpeg",
                   runner=None, progress_cb=None) -> dict:
    """Insert the whole midroll into the middle of the rendered main clip.

    ``runner(cmd, duration_seconds, progress_cb)`` lets the caller reuse the
    app's cancellable FFmpeg wrapper; tests can pass a capturing stub.
    Returns path, split_time, midroll_duration and total duration.
    """
    if not os.path.isfile(str(main_path)):
        raise FileNotFoundError("Основной клип не найден: %s" % main_path)
    if not os.path.isfile(str(midroll_path)):
        raise FileNotFoundError("Видео интеграции не найдено: %s" % midroll_path)
    if clip_duration is None:
        clip_duration = probe_duration(main_path, ffmpeg_bin)
    try:
        clip_duration = max(0.0, float(clip_duration or 0.0))
    except (TypeError, ValueError):
        clip_duration = 0.0
    if split_time is None:
        split_time = midroll_split_time(clip_duration)
    if midroll_duration is None:
        midroll_duration = probe_duration(midroll_path, ffmpeg_bin)
    try:
        midroll_duration = max(0.0, float(midroll_duration or 0.0))
    except (TypeError, ValueError):
        midroll_duration = 0.0

    command = build_midroll_command(
        main_path, midroll_path, output_path, target_w=target_w, target_h=target_h,
        clip_duration=clip_duration, split_time=split_time,
        main_has_audio=main_has_audio, midroll_has_audio=midroll_has_audio,
        midroll_duration=midroll_duration, ffmpeg_bin=ffmpeg_bin)
    total_duration = clip_duration + midroll_duration
    if runner is not None:
        runner(command, total_duration, progress_cb)
    else:
        result = subprocess.run(command, capture_output=True, timeout=3600)
        if result.returncode != 0:
            raise RuntimeError("FFmpeg execution failed: " +
                               (result.stderr or b"").decode("utf-8", "replace").strip())
    return dict(path=str(output_path), split_time=round(split_time, 3),
                midroll_duration=round(midroll_duration, 3),
                duration=round(total_duration, 3))
