"""FFmpeg render pipeline: wrappers, loudness, face tracking and clip composition."""

import json
import math
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager

import numpy as np

from moments import _bridge
from moments._shared import (
    FORMAT_RESOLUTIONS, WIDE_FORMATS,
    LAYOUT_PLAIN, LAYOUT_WEBCAM_TOP, LAYOUT_WEBCAM_SQUARE_BLUR,
    LAYOUT_CENTER_16_9_BLUR, LAYOUT_RETENTION_RINGS,
    LAYOUT_WEBCAM_RETENTION_RINGS,
    LAYOUT_BLUR_SIGMA, LAYOUT_BLUR_BRIGHTNESS, LAYOUT_CENTER_ASPECT,
    LAYOUT_RETENTION_MAIN_PCT, SEPARATOR_HEIGHT, SEPARATOR_COLOR,
)
from moments.preview import (
    WEBCAM_BASE_FRACTION, webcam_base_box, webcam_block_height,
    webcam_crop_box, find_webcam_face, face_detection_available, _get_face_detector,
)
from moments.retention import (
    DEFAULT_RETENTION_STYLE, RETENTION_STYLES,
    render_rings_retention, retention_style_key,
)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FALLBACK_STOP_EVENT = threading.Event()
_FALLBACK_RUN_CONTEXT = type("_RunCtx", (), {"get": lambda self: None})()


def _stop_event():
    return _bridge.resolve("STOP_EVENT", _FALLBACK_STOP_EVENT)


def _app_call(name, *args, **kwargs):
    return _bridge.resolve(name)(*args, **kwargs)


def _ffmpeg_bin():
    return _bridge.resolve("FFMPEG_BIN", _FFMPEG_BIN)



LOCAL_FFMPEG = os.path.join(_PROJECT_DIR, "ffmpeg.exe")
FFMPEG_BIN = LOCAL_FFMPEG if os.path.isfile(LOCAL_FFMPEG) else "ffmpeg"
_FFMPEG_BIN = FFMPEG_BIN
IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
FFMPEG_QUIET_FLAGS = ["-nostdin", "-nostats"]
OUTPUT_VIDEO_FLAGS = ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]

def _popen_ffmpeg(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, log_level="error"):
    """Starts FFmpeg with the quiet flags injected and a hidden console window on Windows.

    log_level="info" is used where frame timestamps are needed (showinfo).
    """
    quiet_flags = _bridge.resolve("FFMPEG_QUIET_FLAGS", FFMPEG_QUIET_FLAGS)
    full_cmd = [cmd[0]] + quiet_flags + ["-loglevel", log_level] + list(cmd[1:])
    kwargs = {}
    if _bridge.resolve("IS_WINDOWS", IS_WINDOWS):
        kwargs["creationflags"] = _bridge.resolve("CREATE_NO_WINDOW", CREATE_NO_WINDOW)
    return subprocess.Popen(full_cmd, stdout=stdout, stderr=stderr, **kwargs)


def _drain_pipe(stream, sink):
    """Reads a pipe to EOF in a background thread so FFmpeg can never block on a full buffer."""
    try:
        data = stream.read()
        if data:
            sink.append(data)
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _terminate_proc(proc):
    """Stops a running FFmpeg process, escalating to kill if it ignores terminate."""
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
    except Exception:
        pass


@contextmanager
def _ffmpeg_frames(cmd, frame_size, timestamps=None, log_level="error", timeout_seconds=3600):
    """Own decoder and diagnostics while the caller consumes one frame at a time."""
    with _bridge.resolve("_owned_ffmpeg", _owned_ffmpeg)(cmd, timeout_seconds, log_level=log_level) as proc:
        def diagnostics():
            try:
                for line in iter(proc.stderr.readline, b""):
                    if timestamps is not None:
                        match = re.search(rb"pts_time:([0-9.]+)", line)
                        if match:
                            timestamps.append(float(match.group(1)))
            finally:
                proc.stderr.close()

        drainer = threading.Thread(target=diagnostics, daemon=True)
        drainer.start()

        def frames():
            while not _stop_event().is_set():
                raw = bytearray()
                while len(raw) < frame_size:
                    chunk = proc.stdout.read(frame_size - len(raw))
                    if not chunk:
                        break
                    raw.extend(chunk)
                if len(raw) != frame_size:
                    break
                yield raw
            proc.wait(timeout=10)
            if _stop_event().is_set():
                raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
            if proc.returncode != 0:
                raise RuntimeError("Не удалось декодировать кадры FFmpeg.")

        try:
            yield frames()
        finally:
            if proc.poll() is None:
                _bridge.resolve("_terminate_proc", _terminate_proc)(proc)
            drainer.join(timeout=5)

@contextmanager
def _owned_ffmpeg(cmd, timeout_seconds=3600, **kwargs):
    """Watchdog also unblocks raw pipe reads when the decoder stalls or is cancelled."""
    if _stop_event().is_set():
        raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
    proc = _bridge.resolve("_popen_ffmpeg", _popen_ffmpeg)(cmd, **kwargs)
    done = threading.Event()
    expired = threading.Event()
    run = _bridge.resolve("_RUN_CONTEXT", _FALLBACK_RUN_CONTEXT).get()
    stop_event = _stop_event()
    event = run.cancelled if run else getattr(stop_event, "legacy", stop_event)
    started = time.monotonic()

    def watch():
        while not done.wait(0.1):
            if event.is_set() or (timeout_seconds and time.monotonic() - started > timeout_seconds):
                if not event.is_set():
                    expired.set()
                _bridge.resolve("_terminate_proc", _terminate_proc)(proc)
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield proc
        if event.is_set():
            raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
        if expired.is_set():
            raise RuntimeError("FFmpeg превысил допустимое время обработки и был остановлен.")
    finally:
        done.set()
        if proc.poll() is None:
            _bridge.resolve("_terminate_proc", _terminate_proc)(proc)
        watcher.join(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def run_subprocess_cancellable(cmd, timeout_seconds=3600, log_level="error", *, allow_nonzero=False):
    """Run an audio/utility pass, draining diagnostics and owning its process to EOF."""
    with _bridge.resolve("_owned_ffmpeg", _owned_ffmpeg)(cmd, timeout_seconds, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, log_level=log_level) as proc:
        err_chunks = []
        drainer = threading.Thread(target=_bridge.resolve("_drain_pipe", _drain_pipe),
                             args=(proc.stderr, err_chunks), daemon=True)
        drainer.start()
        try:
            while proc.poll() is None:
                time.sleep(0.05)
        finally:
            if proc.poll() is None:
                _bridge.resolve("_terminate_proc", _terminate_proc)(proc)
            drainer.join(timeout=5)
        if _stop_event().is_set():
            raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
        stderr_text = b"".join(err_chunks).decode("utf-8", "replace").strip()
        if proc.returncode != 0 and not allow_nonzero:
            raise RuntimeError(f"FFmpeg execution failed: {stderr_text}")
        return stderr_text


def _parse_progress_seconds(line: str) -> float:
    """Parses one -progress line (out_time_us / out_time_ms / out_time) into seconds, -1 if not a time line."""
    if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
        # both fields carry microseconds in FFmpeg's -progress output
        value = line.split("=", 1)[1].strip()
        if value and value != "N/A":
            try:
                return int(value) / 1_000_000.0
            except ValueError:
                return -1.0
        return -1.0
    if line.startswith("out_time="):
        value = line.split("=", 1)[1].strip()
        if value and value != "N/A":
            try:
                hours, minutes, seconds = value.split(":")
                return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            except ValueError:
                return -1.0
    return -1.0


def run_ffmpeg_with_progress(cmd, duration_seconds, progress_cb=None, timeout_seconds=3600):
    """Publish an MP4 only after a successful encode; failed/stopped files stay private."""
    output = cmd[-1]
    partial = os.path.join(os.path.dirname(output),
                           ".%s.%s.partial.mp4" % (os.path.basename(output), uuid.uuid4().hex))
    command = list(cmd[:-1]) + [partial, "-progress", "pipe:1"]
    try:
        with _bridge.resolve("_owned_ffmpeg", _owned_ffmpeg)(command, timeout_seconds) as proc:
            err_chunks = []
            drainer = threading.Thread(target=_bridge.resolve("_drain_pipe", _drain_pipe),
                             args=(proc.stderr, err_chunks), daemon=True)
            state = {"seconds": 0.0}

            def read_progress():
                try:
                    for raw in iter(proc.stdout.readline, b""):
                        seconds = _bridge.resolve("_parse_progress_seconds", _parse_progress_seconds)(raw.decode("utf-8", "replace").strip())
                        state["seconds"] = max(state["seconds"], seconds)
                finally:
                    proc.stdout.close()

            reader = threading.Thread(target=read_progress, daemon=True)
            drainer.start()
            reader.start()
            last_report = 0.0
            try:
                while proc.poll() is None:
                    now = time.monotonic()
                    if progress_cb and duration_seconds and now - last_report > 0.4:
                        try:
                            progress_cb(max(0., min(1., state["seconds"] / duration_seconds)))
                        except Exception:
                            pass
                        last_report = now
                    time.sleep(0.05)
            finally:
                if proc.poll() is None:
                    _bridge.resolve("_terminate_proc", _terminate_proc)(proc)
                reader.join(timeout=5)
                drainer.join(timeout=5)
            if _stop_event().is_set():
                raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
            if proc.returncode != 0:
                raise RuntimeError("FFmpeg execution failed: " +
                                   b"".join(err_chunks).decode("utf-8", "replace").strip())
        if _stop_event().is_set():
            raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
        os.replace(partial, output)
        if progress_cb:
            try:
                progress_cb(1.0)
            except Exception:
                pass
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def _face_centre_in_source(face, src_size):
    """Face centre from the downscaled tracking frame, mapped back to source pixels."""
    scale_x = float(src_size[0]) / float(FACE_TRACK_WIDTH)
    scale_y = float(src_size[1]) / float(FACE_TRACK_HEIGHT)
    return ((float(face[0]) + float(face[2]) / 2.0) * scale_x,
            (float(face[1]) + float(face[3]) / 2.0) * scale_y)


def _track_faces(faces, src_size=None, exclude_box=None, min_width=None):
    """Faces worth following: wide enough and not sitting inside the webcam overlay zone.

    The streamer's self-view is a big, stable, always-present face — the single most
    attractive target for the tracker, and the wrong one on gameplay footage.
    """
    if min_width is None:
        min_width = FACE_TRACK_WIDTH * FACE_TRACK_MIN_RATIO
    qualifying = []
    for face in faces:
        if float(face[2]) < min_width:
            continue
        if exclude_box is not None and src_size:
            centre_x, centre_y = _face_centre_in_source(face, src_size)
            box_x, box_y, box_w, box_h = exclude_box
            if box_x <= centre_x <= box_x + box_w and box_y <= centre_y <= box_y + box_h:
                continue
        qualifying.append(face)
    return qualifying


def face_center_track(video_path, start_t, end_t, src_size=None, exclude_box=None):
    """Follows the largest face across the clip: [(t_rel, x_norm), ...] at FACE_TRACK_FPS.

    A single ffmpeg pass at FACE_TRACK_WIDTH×FACE_TRACK_HEIGHT is enough for a crop that
    only pans horizontally, and keeps YuNet fast (~15 ms per frame).

    src_size + exclude_box (x, y, w, h in source pixels) describe the webcam overlay: faces
    detected there belong to the streamer's self-view, not to what the clip is about.
    """
    if not _bridge.resolve("face_detection_available", face_detection_available)():
        return []
    clip_dur = end_t - start_t
    if clip_dur <= 0:
        return []

    cmd = [
        _ffmpeg_bin(), "-y",
        "-ss", f"{start_t:.3f}",
        "-to", f"{end_t:.3f}",
        "-i", video_path,
        "-vf", f"fps={FACE_TRACK_FPS},scale={FACE_TRACK_WIDTH}:{FACE_TRACK_HEIGHT}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-"
    ]
    frame_size = FACE_TRACK_WIDTH * FACE_TRACK_HEIGHT * 3
    samples = []
    try:
        detector = _bridge.resolve("_get_face_detector", _get_face_detector)(FACE_TRACK_WIDTH, FACE_TRACK_HEIGHT)
        if detector is None:
            return []
        with _bridge.resolve("_ffmpeg_frames", _ffmpeg_frames)(cmd, frame_size) as frames:
            for index, raw in enumerate(frames):
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (FACE_TRACK_HEIGHT, FACE_TRACK_WIDTH, 3))
                _, faces = detector.detect(frame)
                if faces is None or len(faces) == 0:
                    continue
                qualifying = _track_faces(faces, src_size=src_size, exclude_box=exclude_box)
                if not qualifying:
                    continue
                total_area = sum(f[2] * f[3] for f in qualifying) or 1.0
                centre_x = sum((f[0] + f[2] / 2.) * (f[2] * f[3]) for f in qualifying) / total_area
                samples.append((index / float(FACE_TRACK_FPS),
                                float(min(1., max(0., centre_x / FACE_TRACK_WIDTH)))))
    except Exception:
        if _stop_event().is_set():
            raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
        return []
    return samples


def compute_horizontal_tracking_expression(video_path: str, start_t: float, end_t: float,
                                           webcam_pos=None, target_w=1080,
                                           webcam_h=0) -> str:
    """Builds a smooth FFmpeg x-expression that keeps the streamer's face in frame.

    Positions come from the local YuNet detector, then a dead-zone + exponential smoothing
    keeps the camera from twitching on head micro-movements. No face at all → centred crop.

    webcam_pos (with the target size) removes the streamer's self-view from the candidates:
    in the normal crop the overlay is part of the frame, and following it pans the camera
    away from the gameplay it is supposed to show.
    """
    clip_dur = end_t - start_t
    if clip_dur <= 0:
        return "(iw-ow)/2"

    src_size = None
    exclude_box = None
    if webcam_pos and webcam_h:
        src_size = _app_call("probe_video_size", video_path)
        if src_size:
            exclude_box = _bridge.resolve("webcam_base_box", webcam_base_box)(src_size, webcam_pos, target_w, webcam_h)

    try:
        samples = _bridge.resolve("face_center_track", face_center_track)(
            video_path, start_t, end_t, src_size=src_size, exclude_box=exclude_box)
        if not samples:
            return "(iw-ow)/2"

        smoothed = []
        current = samples[0][1]
        for _time, value in samples:
            if abs(value - current) > FACE_DEAD_ZONE:
                current = current * (1.0 - FACE_SMOOTHING) + value * FACE_SMOOTHING
            smoothed.append(current)

        points = [(sample[0], round(value, 4)) for sample, value in zip(samples, smoothed)]
        if not points:
            return "(iw-ow)/2"

        def build_nested_expr(pts, idx):
            if idx >= len(pts) - 1:
                return f"{pts[-1][1]:.4f}"
            t0, r0 = pts[idx]
            t1, r1 = pts[idx + 1]
            dt = max(0.001, t1 - t0)
            dr = r1 - r0
            interp = f"({r0:.4f}+{dr:.4f}*(t-{t0:.2f})/{dt:.2f})"
            if idx == len(pts) - 2:
                return f"if(lte(t,{t1:.2f}),{interp},{r1:.4f})"
            return f"if(lte(t,{t1:.2f}),{interp},{build_nested_expr(pts, idx + 1)})"

        rel_x_expr = build_nested_expr(points, 0)
        # crop so the face sits in the middle: x = rel*iw - ow/2, clamped to the frame
        return f"clip({rel_x_expr}*iw-ow/2,0,iw-ow)"

    except Exception:
        return "(iw-ow)/2"


FACE_TRACK_FPS = 2
FACE_TRACK_WIDTH = 640
FACE_TRACK_HEIGHT = 360
FACE_DEAD_ZONE = 0.04        # ignore head micro-moves (fraction of the frame width)
FACE_SMOOTHING = 0.25        # exponential smoothing factor for the camera path
# only faces this large are treated as the subject: tiny ones are webcam overlays on gameplay
FACE_TRACK_MIN_RATIO = 0.08


def retention_split_height(target_h):
    """(main_h, ret_h) for the retention layout: both even and summing to the canvas."""
    main_h = int(round(target_h * LAYOUT_RETENTION_MAIN_PCT))
    main_h -= main_h % 2
    ret_h = max(2, int(target_h) - main_h - SEPARATOR_HEIGHT)
    ret_h -= ret_h % 2
    main_h = int(target_h) - ret_h - SEPARATOR_HEIGHT
    if main_h % 2:
        main_h -= 2
        ret_h += 2
    return main_h, ret_h

# single-pass fallback when measurement fails; the accurate path uses measured_* values
AUDIO_LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"

def measure_loudness(video_path: str, start_t: float, end_t: float):
    """Measure only the first audio stream, with the same targets as the encode pass."""
    try:
        text = _bridge.resolve("run_subprocess_cancellable", run_subprocess_cancellable)(
            [_ffmpeg_bin(), "-hide_banner", "-ss", f"{start_t:.3f}",
             "-t", f"{max(0.1, end_t - start_t):.3f}", "-i", video_path,
             "-map", "0:a:0", "-vn", "-sn", "-dn",
             "-af", _bridge.resolve("AUDIO_LOUDNORM", AUDIO_LOUDNORM) + ":print_format=json", "-f", "null", "-"],
            timeout_seconds=180, log_level="info")
        start, end = text.rfind("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        data = json.loads(text[start:end + 1])
        if float(data["input_i"]) == float("-inf"):
            return {"silent": True}
        measured = {
            "i": float(data["input_i"]), "tp": float(data["input_tp"]),
            "lra": float(data["input_lra"]), "thresh": float(data["input_thresh"]),
            "offset": float(data.get("target_offset", 0.0)),
        }
        return measured if _valid_loudness(measured) else None
    except Exception:
        if _stop_event().is_set():
            raise RuntimeError("🛑 Бурмалда остановлена пользователем.")
        return None


def _valid_loudness(measured):
    bounds = {"i": (-99, 0), "tp": (-99, 99), "lra": (0, 99),
              "thresh": (-99, 0), "offset": (-99, 99)}
    try:
        return all(math.isfinite(measured[key]) and low <= measured[key] <= high
                   for key, (low, high) in bounds.items())
    except (KeyError, TypeError):
        return False


def build_loudnorm_filter(measured) -> str:
    """Bypass silent tracks; use measured loudnorm only with finite, valid parameters."""
    if measured and measured.get("silent") is True:
        return "anull"
    if not measured or not _valid_loudness(measured):
        return _bridge.resolve("AUDIO_LOUDNORM", AUDIO_LOUDNORM)
    return ("loudnorm=I=-14:TP=-1.5:LRA=11"
            f":measured_I={measured['i']}:measured_TP={measured['tp']}"
            f":measured_LRA={measured['lra']}:measured_thresh={measured['thresh']}"
            f":offset={measured['offset']}"
            ":linear=true:print_format=none")


def _webcam_crop_filter(src_size, webcam_pos, target_w, webcam_h, webcam_zoom,
                        webcam_offset_x, webcam_offset_y, face_point):
    """[0:v] -> [webcam] chain shared by the stacked and blur-square layouts."""
    cam_ar = target_w / float(max(1, webcam_h))
    crop = _bridge.resolve("webcam_crop_box", webcam_crop_box)(src_size, webcam_pos, target_w, webcam_h,
                           webcam_zoom, webcam_offset_x, webcam_offset_y, face_point)
    if crop:
        cam_x, cam_y, cam_w, cam_h = crop
        return (f"[0:v]crop={cam_w}:{cam_h}:{cam_x}:{cam_y},"
                f"scale={target_w}:{webcam_h},setsar=1[webcam]")
    # fallback when the source resolution could not be probed
    if webcam_pos == "Верхний правый угол":
        cam_x_expr, cam_y_expr = "iw-ow", "0"
    elif webcam_pos == "Нижний левый угол":
        cam_x_expr, cam_y_expr = "0", "ih-oh"
    elif webcam_pos == "Нижний правый угол":
        cam_x_expr, cam_y_expr = "iw-ow", "ih-oh"
    elif "центр" in webcam_pos.lower():
        cam_x_expr = "0" if "лев" in webcam_pos.lower() else "iw-ow"
        cam_y_expr = "(ih-oh)/2"
    else:  # Upper Left
        cam_x_expr, cam_y_expr = "0", "0"
    base_fraction = _bridge.resolve("WEBCAM_BASE_FRACTION", WEBCAM_BASE_FRACTION)
    return (f"[0:v]crop=w='min(iw*{base_fraction}, ih*{base_fraction}*{cam_ar:.4f})':"
            f"h='min(ih*{base_fraction}, iw*{base_fraction}/{cam_ar:.4f})':"
            f"x='{cam_x_expr}':y='{cam_y_expr}',scale={target_w}:{webcam_h},setsar=1[webcam]")


def render_clip_ffmpeg(
    video_path: str,
    start_t: float,
    end_t: float,
    ass_path: str,
    output_mp4: str,
    clip_format: str = "9:16",
    crop_offset: str = "Авто-трекинг",
    layout_mode: str = "Обычный кроп",
    webcam_pos: str = "Верхний левый угол",
    webcam_height_pct: float = 30.0,
    webcam_zoom: float = 1.35,
    webcam_offset_x: float = 0.0,
    webcam_offset_y: float = 0.0,
    webcam_face_center: bool = False,
    uniquify: bool = False,
    retention_style: str = RETENTION_STYLES[DEFAULT_RETENTION_STYLE],
    progress_cb=None,
    temp_dir: str = None,
    retention_fps: int = 30
):
    """Renders formatted clip with optional horizontal tracking, streamer webcam layout, and burned-in ASS subtitles using FFmpeg."""
    layout_mode = _app_call("_canonical_layout_mode", layout_mode)
    escaped_ass = _app_call("escape_ffmpeg_path", ass_path)
    target_w, target_h = FORMAT_RESOLUTIONS.get(clip_format, (1080, 1920))
    # two-pass loudness normalisation (-14 LUFS), only when the source actually has audio
    has_audio = _app_call("probe_has_audio", video_path)
    # one continuous take: loudnorm is measured on the untouched source and applied as -af
    loudnorm = _bridge.resolve("build_loudnorm_filter", build_loudnorm_filter)(
        _bridge.resolve("measure_loudness", measure_loudness)(video_path, start_t, end_t)
    ) if has_audio else ""
    # Per-clip invisible jitter: each export gets slightly different geometry, speed and
    # colour, so repeated uploads are not byte-identical while staying visually the same.
    uniq_suffix = ""
    uniq_speed = None
    if uniquify:
        zoom = random.uniform(1.015, 1.035)
        uniq_speed = random.uniform(1.01, 1.025)
        contrast = random.uniform(1.01, 1.04)
        saturation = random.uniform(1.01, 1.05)
        uniq_suffix = (
            f",scale=iw*{zoom:.5f}:ih*{zoom:.5f},crop=iw/{zoom:.5f}:ih/{zoom:.5f},"
            f"eq=contrast={contrast:.4f}:saturation={saturation:.4f},"
            f"noise=alls=2:allf=t+u,setpts=PTS/{uniq_speed:.5f}"
        )
    audio_filter = loudnorm
    if has_audio and uniq_speed is not None:
        audio_filter = ((audio_filter + ",") if audio_filter else "") + "atempo=%.5f" % uniq_speed
    audio_args = ["-af", audio_filter] if has_audio else []

    encoder_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    encode_tail = encoder_args + audio_args + OUTPUT_VIDEO_FLAGS + [output_mp4]

    # 1:1 and 16:9 keep the streamer inside the picture already: stacking the webcam on
    # top would show the same face twice, so these formats always fall back to a crop.
    blur_square_layout = (layout_mode == LAYOUT_WEBCAM_SQUARE_BLUR
                          and clip_format not in WIDE_FORMATS)
    center_blur_layout = (layout_mode == LAYOUT_CENTER_16_9_BLUR
                          and clip_format not in WIDE_FORMATS)
    use_webcam_layout = (layout_mode in (LAYOUT_WEBCAM_TOP, LAYOUT_WEBCAM_SQUARE_BLUR)
                         and clip_format not in WIDE_FORMATS)
    retention_layout = (layout_mode == LAYOUT_RETENTION_RINGS
                        and clip_format not in WIDE_FORMATS)
    webcam_retention_layout = (layout_mode == LAYOUT_WEBCAM_RETENTION_RINGS
                               and clip_format not in WIDE_FORMATS)
    src_size = None
    face_point = None
    webcam_h = _bridge.resolve("webcam_block_height", webcam_block_height)(target_h, webcam_height_pct)
    if use_webcam_layout or webcam_retention_layout:
        src_size = _app_call("probe_video_size", video_path)
        face_block_h = _bridge.resolve("retention_split_height", retention_split_height)(target_h)[0] if webcam_retention_layout else webcam_h
        if webcam_face_center:
            face_point = _bridge.resolve("find_webcam_face", find_webcam_face)(
                video_path, src_size, webcam_pos, target_w,
                                          face_block_h, start_t, end_t)
            if face_point is None and _bridge.resolve("face_detection_available", face_detection_available)():
                # No streamer face anywhere in the webcam zone during this clip (fullscreen
                # insert, ad break, cut-away): a plain crop beats an empty piece of interface.
                if webcam_retention_layout:
                    webcam_retention_layout = False
                    retention_layout = True
                else:
                    use_webcam_layout = False

    if use_webcam_layout or center_blur_layout or webcam_retention_layout:
        # The game picture is already framed; tracking would only shift it off centre.
        x_expr = "(iw-ow)/2"
    elif crop_offset == "Авто-трекинг" and clip_format != "16:9":
        # the overlay is part of the frame in a normal crop, so tracking must not chase it
        x_expr = _bridge.resolve("compute_horizontal_tracking_expression",
                                 compute_horizontal_tracking_expression)(
            video_path, start_t, end_t,
            webcam_pos=webcam_pos, target_w=target_w, webcam_h=webcam_h)
    elif crop_offset == "Левее":
        x_expr = "(iw-ow)*0.1"
    elif crop_offset == "Правее":
        x_expr = "(iw-ow)*0.9"
    else:
        x_expr = "(iw-ow)/2"

    if retention_layout or webcam_retention_layout:
        # The top ~62% keeps the stream (or the streamer webcam) with subtitles already
        # burned in; the lower strip is a procedural retention game (or random footage
        # from retention_bg/ when that style is selected).
        main_h, ret_h = _bridge.resolve("retention_split_height", retention_split_height)(target_h)
        clip_duration = max(0.0, end_t - start_t)
        footage_style = str(retention_style or "").strip() == _bridge.resolve(
            "RETENTION_BG_STYLE", "Видео из папки retention_bg/")
        playlist = _app_call("_build_retention_playlist", clip_duration) if footage_style else []
        ret_mp4 = None
        try:
            retention_dir = temp_dir or (os.path.dirname(ass_path) or None)
            retention_share = 0.2
            retention_fps_value = max(1, int(retention_fps or 30))

            def retention_progress(frame_index, total_frames):
                if progress_cb is None or not total_frames:
                    return
                fraction = min(1.0, (float(frame_index) + 1.0) / float(total_frames))
                try:
                    progress_cb(fraction * retention_share)
                except Exception:
                    pass

            def encode_progress(fraction):
                if progress_cb is None:
                    return
                try:
                    clamped = max(0.0, min(1.0, float(fraction)))
                    progress_cb(retention_share + clamped * (1.0 - retention_share))
                except Exception:
                    pass

            if playlist:
                footage_args = []
                for footage_path in playlist:
                    footage_args += ["-an", "-i", footage_path]
                scale_crop = (f"scale={target_w}:{ret_h}:force_original_aspect_ratio=increase,"
                              f"crop={target_w}:{ret_h},setsar=1")
                if len(playlist) == 1:
                    bottom = (f"[1:v]{scale_crop},"
                              f"trim=duration={clip_duration:.3f},"
                              f"setpts=PTS-STARTPTS[bot]")
                else:
                    chains = []
                    for index in range(len(playlist)):
                        chains.append(f"[{index + 1}:v]{scale_crop}[v{index}]")
                    concat_inputs = "".join(f"[v{index}]" for index in range(len(playlist)))
                    chains.append(f"{concat_inputs}concat=n={len(playlist)}:v=1:a=0,"
                                  f"trim=duration={clip_duration:.3f},"
                                  f"setpts=PTS-STARTPTS[bot]")
                    bottom = ";".join(chains)
            else:
                fd, ret_mp4 = tempfile.mkstemp(prefix="bc_retention_", suffix=".mp4",
                                               dir=retention_dir)
                os.close(fd)
                procedural_style = ("rings" if footage_style
                                    else _bridge.resolve("retention_style_key", retention_style_key)(retention_style))
                _bridge.resolve("render_rings_retention", render_rings_retention)(
                    ret_mp4, target_w, ret_h, end_t - start_t,
                                       fps=retention_fps_value, ffmpeg_bin=_ffmpeg_bin(),
                                       style=procedural_style,
                                       stop_event=_stop_event(),
                                       progress_cb=retention_progress)
                bottom = (f"[1:v]scale={target_w}:{ret_h}:force_original_aspect_ratio=increase,"
                          f"crop={target_w}:{ret_h},setsar=1[bot]")
                footage_args = ["-i", ret_mp4]
            pad_top = (f"pad={target_w}:{main_h + SEPARATOR_HEIGHT}:0:0:"
                       f"color={SEPARATOR_COLOR},subtitles='{escaped_ass}'[top]")
            if webcam_retention_layout:
                webcam_crop = _bridge.resolve("_webcam_crop_filter", _webcam_crop_filter)(
                    src_size, webcam_pos, target_w, main_h, webcam_zoom,
                    webcam_offset_x, webcam_offset_y, face_point)
                top = f"[webcam]{pad_top}"
                top_chain = webcam_crop
            else:
                main_ar = target_w / float(main_h)
                top = (f"[0:v]crop=w='min(iw,ih*{main_ar:.4f})':h='min(ih,iw/{main_ar:.4f})'"
                       f":x='{x_expr}':y='(ih-oh)/2',scale={target_w}:{main_h},setsar=1,"
                       f"{pad_top}")
                top_chain = None
            # jitter the finished stack so the game and the rings stay in sync
            stack = f"[top][bot]vstack=inputs=2,setsar=1{uniq_suffix}[v]"
            if top_chain:
                filter_complex_str = ";".join((top_chain, top, bottom, stack))
            else:
                filter_complex_str = ";".join((top, bottom, stack))

            cmd = [
                _ffmpeg_bin(), "-y",
                "-ss", f"{start_t:.3f}",
                "-to", f"{end_t:.3f}",
                "-i", video_path,
            ] + footage_args + [
                "-filter_complex", filter_complex_str,
                "-map", "[v]",
                "-map", "0:a:0?",
            ] + encode_tail
            _bridge.resolve("run_ffmpeg_with_progress", run_ffmpeg_with_progress)(cmd, end_t - start_t, progress_cb=encode_progress)
        finally:
            if ret_mp4:
                try:
                    os.remove(ret_mp4)
                except OSError:
                    pass
        return

    if center_blur_layout:
        # Full-height blurred backdrop with the whole 16:9 picture scaled to the canvas
        # width and centred; the blurred bands above/below hold the subtitle safe area.
        main_h = int(round(target_w / LAYOUT_CENTER_ASPECT))
        main_h = max(2, main_h - main_h % 2)
        background = (f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                      f"crop={target_w}:{target_h},gblur=sigma={LAYOUT_BLUR_SIGMA},"
                      f"eq=brightness={LAYOUT_BLUR_BRIGHTNESS},setsar=1[bg]")
        main_frame = (f"[0:v]scale={target_w}:{main_h}:"
                      f"force_original_aspect_ratio=decrease,setsar=1[main]")
        compose = (f"[bg][main]overlay=0:(H-h)/2[comp];"
                   f"[comp]subtitles='{escaped_ass}'{uniq_suffix}[v]")

        filter_complex_str = ";".join((background, main_frame, compose))

        cmd = [
            _ffmpeg_bin(), "-y",
            "-ss", f"{start_t:.3f}",
            "-to", f"{end_t:.3f}",
            "-i", video_path,
            "-filter_complex", filter_complex_str,
            "-map", "[v]",
            "-map", "0:a:0?",
        ] + encode_tail
    elif use_webcam_layout and blur_square_layout:
        # Full-height blurred backdrop with the webcam on top and a centred 1:1 game
        # square below it; the remaining blurred strip is the subtitle safe area.
        main_size = min(target_w, target_h - webcam_h - SEPARATOR_HEIGHT)
        main_size = max(2, main_size - main_size % 2)
        webcam_crop = _bridge.resolve("_webcam_crop_filter", _webcam_crop_filter)(src_size, webcam_pos, target_w, webcam_h,
                                          webcam_zoom, webcam_offset_x, webcam_offset_y,
                                          face_point)
        background = (f"[0:v]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                      f"crop={target_w}:{target_h},gblur=sigma={LAYOUT_BLUR_SIGMA},"
                      f"eq=brightness={LAYOUT_BLUR_BRIGHTNESS},setsar=1[bg]")
        main_crop = (f"[0:v]crop=w='min(iw,ih)':h='min(iw,ih)'"
                     f":x='(iw-ow)/2':y='(ih-oh)/2',"
                     f"scale={main_size}:{main_size},setsar=1[main]")
        compose = (f"[bg][webcam]overlay=0:0[withcam];"
                   f"[withcam][main]overlay=0:{webcam_h + SEPARATOR_HEIGHT}[comp];"
                   f"[comp]subtitles='{escaped_ass}'{uniq_suffix}[v]")

        filter_complex_str = ";".join((webcam_crop, background, main_crop, compose))

        cmd = [
            _ffmpeg_bin(), "-y",
            "-ss", f"{start_t:.3f}",
            "-to", f"{end_t:.3f}",
            "-i", video_path,
            "-filter_complex", filter_complex_str,
            "-map", "[v]",
            "-map", "0:a:0?",
        ] + encode_tail
    elif use_webcam_layout:
        main_h = target_h - webcam_h - SEPARATOR_HEIGHT

        main_ar = target_w / float(main_h)

        webcam_crop = _bridge.resolve("_webcam_crop_filter", _webcam_crop_filter)(src_size, webcam_pos, target_w, webcam_h,
                                          webcam_zoom, webcam_offset_x, webcam_offset_y,
                                          face_point)

        # the separator is a padded band on top of the main picture: same timestamps as the
        # video, unlike a separate color source, and the stack height stays exactly target_h
        main_crop = (f"[0:v]crop=w='min(iw, ih*{main_ar:.4f})':h='min(ih, iw/{main_ar:.4f})'"
                     f":x='{x_expr}':y='(ih-oh)/2',scale={target_w}:{main_h},setsar=1,"
                     f"pad={target_w}:{main_h + SEPARATOR_HEIGHT}:0:{SEPARATOR_HEIGHT}"
                     f":color={SEPARATOR_COLOR}[main]")
        vstack_subs = (f"[webcam][main]vstack=inputs=2,setsar=1[stacked];"
                       f"[stacked]subtitles='{escaped_ass}'{uniq_suffix}[v]")

        filter_complex_str = ";".join((webcam_crop, main_crop, vstack_subs))

        cmd = [
            _ffmpeg_bin(), "-y",
            "-ss", f"{start_t:.3f}",
            "-to", f"{end_t:.3f}",
            "-i", video_path,
            "-filter_complex", filter_complex_str,
            "-map", "[v]",
            "-map", "0:a:0?",
        ] + encode_tail
    else:
        if clip_format == "9:16":
            crop_scale_filter = f"crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='{x_expr}':y='(ih-oh)/2',scale=1080:1920,setsar=1"
        elif clip_format == "4:5":
            crop_scale_filter = f"crop=w='min(iw,ih*4/5)':h='min(ih,iw*5/4)':x='{x_expr}':y='(ih-oh)/2',scale=1080:1350,setsar=1"
        elif clip_format == "1:1":
            crop_scale_filter = f"crop=w='min(iw,ih)':h='min(ih,iw)':x='{x_expr}':y='(ih-oh)/2',scale=1080:1080,setsar=1"
        elif clip_format == "16:9":
            crop_scale_filter = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(1920-iw)/2:(1080-ih)/2,setsar=1"
        else:
            crop_scale_filter = f"crop=w='min(iw,ih*9/16)':h='min(ih,iw*16/9)':x='{x_expr}':y='(ih-oh)/2',scale={target_w}:{target_h},setsar=1"

        vf_filter = f"{crop_scale_filter},subtitles='{escaped_ass}'{uniq_suffix}"

        cmd = [
            _ffmpeg_bin(), "-y",
            "-ss", f"{start_t:.3f}",
            "-to", f"{end_t:.3f}",
            "-i", video_path,
            "-vf", vf_filter,
            "-map", "0:v:0", "-map", "0:a:0?",
        ] + encode_tail

    _bridge.resolve("run_ffmpeg_with_progress", run_ffmpeg_with_progress)(cmd, end_t - start_t, progress_cb=progress_cb)


