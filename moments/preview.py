"""Still-frame preview: frame grabbing, YuNet face detection, webcam geometry and drawing."""

import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

from moments import _bridge
from moments._shared import (
    FORMAT_RESOLUTIONS,
    LAYOUT_BLUR_BRIGHTNESS,
    LAYOUT_CENTER_ASPECT,
    LAYOUT_CENTER_16_9_BLUR,
    LAYOUT_RETENTION_RINGS,
    LAYOUT_WEBCAM_RETENTION_RINGS,
    LAYOUT_WEBCAM_SQUARE_BLUR,
    LAYOUT_WEBCAM_TOP,
    SEPARATOR_HEIGHT,
    WIDE_FORMATS,
)
from moments.retention import (
    RETENTION_STYLES,
    render_rings_still,
    retention_style_key,
)

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACE_MODEL_PATH = os.path.join(_PROJECT_DIR, "models", "face_detection_yunet_2023mar.onnx")
FACE_CACHE_MAX_ENTRIES = 2000

WEBCAM_BASE_FRACTION = 0.35
# "По центру слева/справа": the search zone is a third of the width, vertically 20-80%
WEBCAM_SIDE_FRACTION = 1.0 / 3.0
WEBCAM_CENTRE_TOP = 0.20
WEBCAM_CENTRE_BOTTOM = 0.80

# --- Webcam crop preview (one still frame) ---------------------------------

# A preview is a sanity check before a 40-minute run, so it stays cheap: one frame,
# one crop rectangle, no decoding of the whole clip.
PREVIEW_MAX_WIDTH = 960
PREVIEW_DEFAULT_FRACTION = 0.25          # frame position when the user leaves the second empty
PREVIEW_ZONE_COLOR = (56, 189, 248)      # RGB — search zone (thin, cool)
PREVIEW_BOX_COLOR = (250, 204, 21)       # RGB — the actual webcam crop (thick, bright)
PREVIEW_FACE_COLOR = (34, 197, 94)       # RGB — detected face centre
PREVIEW_ZONE_THICKNESS = 2
PREVIEW_BOX_THICKNESS = 5

_CV2_MODULE = None
_CV2_CHECKED = False
_FACE_DETECTOR = None
_FACE_CACHE = {}


def _cfg(name):
    return _bridge.resolve(name, globals()[name])


def _format_resolutions():
    return _bridge.resolve("FORMAT_RESOLUTIONS", FORMAT_RESOLUTIONS)


def _wide_formats():
    return _bridge.resolve("WIDE_FORMATS", WIDE_FORMATS)


def _face_model_path():
    return _bridge.resolve("FACE_MODEL_PATH", FACE_MODEL_PATH)


def _load_cv2():
    """Imports OpenCV once; returns None when it is not installed (feature degrades)."""
    global _CV2_MODULE, _CV2_CHECKED
    if not _CV2_CHECKED:
        _CV2_CHECKED = True
        try:
            import cv2  # noqa: PLC0415
            _CV2_MODULE = cv2
        except Exception:
            _CV2_MODULE = None
    return _CV2_MODULE


def face_detection_available() -> bool:
    return _load_cv2() is not None and os.path.isfile(_face_model_path())


def _get_face_detector(width, height):
    global _FACE_DETECTOR
    cv2 = _load_cv2()
    model_path = _face_model_path()
    if cv2 is None or not os.path.isfile(model_path):
        return None
    try:
        if _FACE_DETECTOR is None:
            _FACE_DETECTOR = cv2.FaceDetectorYN.create(model_path, "", (int(width), int(height)),
                                                      score_threshold=0.5, nms_threshold=0.3, top_k=20)
        else:
            _FACE_DETECTOR.setInputSize((int(width), int(height)))
        return _FACE_DETECTOR
    except Exception:
        return None


def detect_face_group(video_path, region, sample_time):
    """Returns (centre_x, centre_y) of the biggest detected face inside region, or None.

    Region is (x, y, w, h) in source pixels; the frame is sampled once at sample_time.
    """
    key = (video_path, tuple(int(v) for v in region), round(float(sample_time), 1))
    if key in _FACE_CACHE:
        return _FACE_CACHE[key]

    result = None
    cv2 = _load_cv2()
    model_path = _face_model_path()
    try:
        if cv2 is not None and os.path.isfile(model_path):
            capture = cv2.VideoCapture(video_path)
            try:
                if capture.isOpened():
                    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(sample_time)) * 1000.0)
                    ok, frame = capture.read()
                else:
                    ok, frame = False, None
            finally:
                capture.release()

            if ok and frame is not None:
                x0, y0, box_w, box_h = (int(v) for v in region)
                x0 = max(0, x0)
                y0 = max(0, y0)
                box_w = min(box_w, frame.shape[1] - x0)
                box_h = min(box_h, frame.shape[0] - y0)
                if box_w > 16 and box_h > 16:
                    detector = _bridge.resolve("_get_face_detector", _get_face_detector)(box_w, box_h)
                    if detector is not None:
                        _, faces = detector.detect(frame[y0:y0 + box_h, x0:x0 + box_w])
                        if faces is not None and len(faces) > 0:
                            main = max(faces, key=lambda f: f[2] * f[3])
                            result = (float(x0 + main[0] + main[2] / 2.0),
                                      float(y0 + main[1] + main[3] / 2.0))
    except Exception:
        result = None

    max_entries = _cfg("FACE_CACHE_MAX_ENTRIES")
    if len(_FACE_CACHE) >= max_entries:
        _FACE_CACHE.clear()
    _FACE_CACHE[key] = result
    return result


def _webcam_layout(position):
    """Splits a position label into (mode, anchored_left, anchored_top).

    mode "corner" means the base box hugs that corner, "side" means the centre-left /
    centre-right zone (left or right third of the frame, vertically centred).
    """
    label = (position or "").strip().lower()
    is_left = "лев" in label
    if "центр" in label:
        return ("side", is_left, True)
    return ("corner", is_left, (position or "").strip().startswith("Верхний"))


def webcam_block_height(target_h, webcam_height_pct=30.0) -> int:
    """Even pixel height of the webcam block: yuv420p needs even numbers, and the stacked
    frame keeps the exact target height only when the seam sits on an even row.
    """
    try:
        height = int(round(float(target_h) * (float(webcam_height_pct) / 100.0)))
    except (TypeError, ValueError):
        height = int(round(float(target_h) * 0.30))
    height -= height % 2              # yuv420p needs even heights
    return max(2, height)


def webcam_base_box(src_size, corner, target_w, webcam_h):
    """Allowable area (x, y, w, h) the webcam crop may slide in for this position."""
    src_w, src_h = src_size
    cam_ar = target_w / float(max(1, webcam_h))
    mode, is_left, anchored_top = _webcam_layout(corner)

    if mode == "side":
        zone_w = src_w * WEBCAM_SIDE_FRACTION
        zone_h = src_h * (WEBCAM_CENTRE_BOTTOM - WEBCAM_CENTRE_TOP)
        base_w = min(zone_w, zone_h * cam_ar)
        base_h = base_w / cam_ar
        x0 = 0.0 if is_left else src_w - base_w
        y0 = src_h * WEBCAM_CENTRE_TOP + (zone_h - base_h) / 2.0
    else:
        base_w = min(src_w * WEBCAM_BASE_FRACTION, src_h * WEBCAM_BASE_FRACTION * cam_ar)
        base_h = base_w / cam_ar
        x0 = 0.0 if is_left else src_w - base_w
        y0 = 0.0 if anchored_top else src_h - base_h

    x0 = max(0, min(int(round(x0)), max(0, int(src_w - base_w))))
    y0 = max(0, min(int(round(y0)), max(0, int(src_h - base_h))))
    return (x0, y0, int(base_w), int(base_h))


def find_webcam_face(video_path, src_size, position, target_w, webcam_h, start_t, end_t):
    """Searches the webcam zone for a streamer face at 50/25/75% of the clip."""
    if not src_size:
        return None
    base_box = _bridge.resolve("webcam_base_box", webcam_base_box)(
        src_size, position, target_w, webcam_h)
    clip_len = max(0.0, end_t - start_t)
    detect = _bridge.resolve("detect_face_group", detect_face_group)
    for fraction in (0.5, 0.25, 0.75):
        point = detect(video_path, base_box, start_t + clip_len * fraction)
        if point is not None:
            return point
    return None


def webcam_crop_box(src_size, corner, target_w, webcam_h, zoom=1.0, offset_x=0.0, offset_y=0.0, face=None):
    """Crop rectangle for the webcam block.

    zoom shrinks the box. Without a face the offsets sweep the window over the whole
    source frame — 0 % sits at the corner's outer edge, 100 % at the opposite edge —
    so a webcam under an overlay (radar, scoreboard, browser bars) can still be cut
    out. With a face the window is centred on it and the offsets become a manual
    nudge toward the opposite edge (0 % = exactly on the face).
    Returns even-sized (x, y, w, h) or None when the source size is unknown.
    """
    if not src_size:
        return None
    src_w, src_h = src_size
    cam_ar = target_w / float(max(1, webcam_h))
    region_x, region_y, region_w, region_h = _bridge.resolve("webcam_base_box", webcam_base_box)(
        src_size, corner, target_w, webcam_h)
    mode, is_left, anchored_top = _webcam_layout(corner)

    zoom = max(1.0, float(zoom or 1.0))
    w = max(2, min(int(region_w / zoom) // 2 * 2, src_w // 2 * 2))
    h = max(2, min(int(round(w / cam_ar)) // 2 * 2, src_h // 2 * 2))
    slack_x = max(0, region_w - w)
    slack_y = max(0, region_h - h)
    # the window may travel across the whole picture, not only inside its detection zone
    full_x = max(0, src_w - w)
    full_y = max(0, src_h - h)
    offset_x = max(0.0, min(100.0, float(offset_x or 0.0)))
    offset_y = max(0.0, min(100.0, float(offset_y or 0.0)))

    if face is not None:
        # anchor on the face (never outside its search zone), then nudge toward the
        # frame's opposite edge — 0 % reproduces the old automatic centring
        base_x = max(region_x, min(int(round(face[0] - w / 2.0)), region_x + slack_x))
        base_y = max(region_y, min(int(round(face[1] - h / 2.0)), region_y + slack_y))
        if is_left:
            x = base_x + int(round((full_x - base_x) * offset_x / 100.0))
        else:
            x = base_x - int(round(base_x * offset_x / 100.0))
        if anchored_top:
            y = base_y + int(round((full_y - base_y) * offset_y / 100.0))
        else:
            y = base_y - int(round(base_y * offset_y / 100.0))
    elif mode == "side":
        # edge-to-edge horizontally (0 % already hugs the chosen side), but keep the
        # vertically centred zone as 0 % so a default centre-left/right webcam does
        # not jump to the top of the screen
        start_x = 0 if is_left else full_x
        end_x = full_x if is_left else 0
        x = int(round(start_x + (end_x - start_x) * offset_x / 100.0))
        y = int(round(region_y + (full_y - region_y) * offset_y / 100.0))
    else:
        # 0 % reproduces the old corner position; 100 % reaches the opposite frame edge
        start_x = region_x if is_left else region_x + slack_x
        start_y = region_y if anchored_top else region_y + slack_y
        end_x = full_x if is_left else 0
        end_y = full_y if anchored_top else 0
        x = int(round(start_x + (end_x - start_x) * offset_x / 100.0))
        y = int(round(start_y + (end_y - start_y) * offset_y / 100.0))

    # final guard: always a valid rectangle inside the source frame
    x = max(0, min(x, full_x))
    y = max(0, min(y, full_y))
    return (x // 2 * 2, y // 2 * 2, w, h)


def webcam_preview_geometry(src_size, clip_format="9:16", webcam_pos="Верхний левый угол",
                            webcam_height_pct=30.0, webcam_zoom=1.35,
                            webcam_offset_x=0.0, webcam_offset_y=0.0, face=None):
    """(zone, box) in source pixels: the search area and the exact crop of the webcam.

    Both come from the render path itself (webcam_base_box / webcam_crop_box), so the
    preview cannot drift away from what render_clip_ffmpeg will actually cut.
    """
    if not src_size:
        return None, None
    target_w, target_h = _format_resolutions().get(str(clip_format or "9:16"), (1080, 1920))
    webcam_h = _bridge.resolve("webcam_block_height", webcam_block_height)(target_h, webcam_height_pct)
    zone = _bridge.resolve("webcam_base_box", webcam_base_box)(
        src_size, webcam_pos, target_w, webcam_h)
    box = _bridge.resolve("webcam_crop_box", webcam_crop_box)(
        src_size, webcam_pos, target_w, webcam_h,
        webcam_zoom, webcam_offset_x, webcam_offset_y, face)
    return zone, box


def _draw_rect(canvas, rect, color, thickness):
    """Rectangle drawn straight into a uint8 HxWx3 array — no cv2 dependency here."""
    x, y, w, h = (int(v) for v in rect)
    height, width = canvas.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    t = max(1, int(thickness))
    canvas[y0:y1, x0:min(x1, x0 + t)] = color
    canvas[y0:y1, max(x0, x1 - t):x1] = color
    canvas[y0:min(y1, y0 + t), x0:x1] = color
    canvas[max(y0, y1 - t):y1, x0:x1] = color


def draw_webcam_preview(frame, zone, box, face=None):
    """Copy of the frame with the search zone and the crop rectangle drawn on top."""
    if frame is None:
        return None
    canvas = np.array(frame, dtype=np.uint8, copy=True)
    if zone:
        _draw_rect(canvas, zone, PREVIEW_ZONE_COLOR, PREVIEW_ZONE_THICKNESS)
    if box:
        _draw_rect(canvas, box, PREVIEW_BOX_COLOR, PREVIEW_BOX_THICKNESS)
    if face:
        radius = max(4, min(canvas.shape[:2]) // 60)
        _draw_rect(canvas, (int(face[0]) - radius, int(face[1]) - radius,
                            radius * 2, radius * 2), PREVIEW_FACE_COLOR, 2)
    return canvas


def _grab_preview_frame_ffmpeg(video_path: str, seconds: float = 0.0):
    """Fallback frame reader: FFmpeg writes one PNG, PIL decodes it."""
    png_path = os.path.join(tempfile.mkdtemp(prefix="preview_"), "frame.png")
    try:
        ffmpeg_bin = _bridge.resolve("FFMPEG_BIN", "ffmpeg")
        cmd = [ffmpeg_bin, "-y", "-hide_banner", "-nostdin", "-loglevel", "error"]
        if seconds and seconds > 0:
            cmd += ["-ss", "%.3f" % float(seconds)]
        cmd += ["-i", video_path, "-frames:v", "1", png_path]
        kwargs = {}
        if _bridge.resolve("IS_WINDOWS", os.name == "nt"):
            kwargs["creationflags"] = _bridge.resolve("CREATE_NO_WINDOW",
                                                      getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       timeout=120, **kwargs)
        from PIL import Image  # noqa: PLC0415 — optional at import time, always present with gradio
        with Image.open(png_path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None
    finally:
        shutil.rmtree(os.path.dirname(png_path), ignore_errors=True)


def grab_preview_frame(video_path: str, seconds: float = 0.0):
    """One RGB frame as a numpy array, or None. OpenCV first, FFmpeg as the fallback."""
    cv2 = _load_cv2()
    if cv2 is not None:
        try:
            cap = cv2.VideoCapture(video_path)
            try:
                if seconds and seconds > 0:
                    cap.set(cv2.CAP_PROP_POS_MSEC, float(seconds) * 1000.0)
                ok, frame = cap.read()
            finally:
                cap.release()
            if ok and frame is not None:
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        except Exception:
            pass
    return _grab_preview_frame_ffmpeg(video_path, seconds)


def _fit_preview(canvas, max_width: int = PREVIEW_MAX_WIDTH):
    """Caps the preview width: a 4K still does not need to cross the wire at full size."""
    if canvas is None:
        return None
    height, width = canvas.shape[:2]
    # frames are downscaled by FFmpeg's own scaler below; without it fall back to slicing
    if width <= max_width:
        return canvas
    try:
        from PIL import Image  # noqa: PLC0415
        scale = max_width / float(width)
        resized = Image.fromarray(canvas).resize(
            (max_width, max(1, int(round(height * scale)))), Image.LANCZOS)
        return np.asarray(resized, dtype=np.uint8)
    except Exception:
        step = int(np.ceil(width / float(max_width)))
        return canvas[::step, ::step]


def preview_webcam_crop(
    video_file,
    local_path_input,
    clip_format="9:16",
    webcam_pos="Верхний левый угол",
    webcam_height_pct=30.0,
    webcam_zoom=1.35,
    webcam_offset_x=0.0,
    webcam_offset_y=0.0,
    webcam_face_center=False,
    preview_seconds=0,
):
    """One still frame with the webcam crop box drawn on it → (image, status markdown).

    The rectangle comes from the same helpers the renderer uses, so a wrong zoom or a
    wrong corner is visible before the first minute of encoding is spent.
    """
    raw_path, source_error = _bridge.resolve("resolve_video_source", None)(video_file, local_path_input)
    if source_error:
        return None, source_error
    video_path = raw_path

    duration = _bridge.resolve("probe_video_duration", None)(video_path)
    try:
        second = float(preview_seconds or 0)
    except (TypeError, ValueError):
        second = 0.0
    if second <= 0:
        second = (duration or 0.0) * PREVIEW_DEFAULT_FRACTION
    if duration:
        second = max(0.0, min(second, max(0.0, duration - 0.05)))

    src_size = _bridge.resolve("probe_video_size", None)(video_path)
    if not src_size:
        return None, "⚠️ Не удалось определить размер кадра — предпросмотр недоступен."

    frame = _bridge.resolve("grab_preview_frame", grab_preview_frame)(video_path, second)
    if frame is None:
        return None, "⚠️ Не удалось прочитать кадр из видео."

    target_w, target_h = _format_resolutions().get(str(clip_format or "9:16"), (1080, 1920))
    webcam_h = webcam_block_height(target_h, webcam_height_pct)

    face = None
    if webcam_face_center:
        # same frame first (exactly what the user sees), then the render-path 3-sample search
        zone_box = webcam_base_box(src_size, webcam_pos, target_w, webcam_h)
        face = _bridge.resolve("detect_face_group", detect_face_group)(video_path, zone_box, second)
        if face is None:
            face = _bridge.resolve("find_webcam_face", find_webcam_face)(
                video_path, src_size, webcam_pos, target_w, webcam_h, second, second + 1.0)

    zone, box = _bridge.resolve("webcam_preview_geometry", webcam_preview_geometry)(
        src_size, clip_format, webcam_pos, webcam_height_pct,
        webcam_zoom, webcam_offset_x, webcam_offset_y, face)
    canvas = _fit_preview(draw_webcam_preview(frame, zone, box, face))

    format_mmss = _bridge.resolve("_format_mmss", None)
    if format_mmss is None:
        def format_mmss(value):
            total = max(0, int(round(float(value))))
            return "%02d:%02d" % (total // 60, total % 60)
    notes = ["кадр %s" % format_mmss(second), "источник %d×%d" % (src_size[0], src_size[1])]
    if box:
        notes.append("рамка %d×%d в (%d, %d)" % (box[2], box[3], box[0], box[1]))
    if face:
        notes.append("рамка наведена на лицо")
    elif webcam_face_center:
        notes.append("лицо не найдено — рамка по смещениям")
    if str(clip_format or "") in _wide_formats():
        notes.append("⚠️ для %s режим «Вебка сверху» отключён: вебка уже внутри кадра" % clip_format)
    return canvas, "👁 Предпросмотр: " + "; ".join(notes)


def load_preview_still(video_file, local_path_input, preview_seconds=0, cache=None, force=False):
    """One bounded RGB still per session. Geometry changes never call this decoder."""
    path, error = _bridge.resolve("resolve_video_source", None)(video_file, local_path_input)
    if error:
        return None, error
    try:
        info = os.stat(path)
        second = float(preview_seconds or 0)
        if not math.isfinite(second) or second < 0:
            return None, "⚠️ Секунда предпросмотра должна быть конечным неотрицательным числом."
        key = (os.path.abspath(path), info.st_size, info.st_mtime_ns, second)
        if cache and tuple(cache.get("key", ())) == key and not force:
            return cache, ""
        duration = _bridge.resolve("probe_video_duration", None)(path)
        actual = second if second > 0 else (duration or 0.) * PREVIEW_DEFAULT_FRACTION
        if duration:
            actual = min(actual, max(0., duration - .05))
        frame = _bridge.resolve("grab_preview_frame", grab_preview_frame)(path, actual)
        if frame is None:
            return None, "⚠️ Не удалось прочитать кадр из видео."
        source_size = (frame.shape[1], frame.shape[0])
        frame = _fit_preview(frame)
        return dict(key=key, frame=frame, source_size=source_size,
                    second=actual, faces={}), ""
    except Exception as error:
        # The preview must never take the whole tab down: a cancelled probe, a locked
        # file or a decoder failure all become one readable status line.
        return None, "⚠️ Не удалось загрузить стоп-кадр: " + str(error)


def _preview_face(cache, zone):
    """Detect on the cached still, with a private YuNet instance and no video seek."""
    key = ",".join(str(int(v)) for v in zone)
    if key in cache["faces"]:
        return cache["faces"][key]
    cv2 = _bridge.resolve("_load_cv2", _load_cv2)()
    point = None
    model_path = _face_model_path()
    if cv2 is not None and os.path.isfile(model_path):
        frame = cache["frame"]
        sx = frame.shape[1] / cache["source_size"][0]
        sy = frame.shape[0] / cache["source_size"][1]
        x, y, w, h = (int(v) for v in (zone[0] * sx, zone[1] * sy, zone[2] * sx, zone[3] * sy))
        patch = frame[y:y+h, x:x+w]
        try:
            if patch.shape[0] > 16 and patch.shape[1] > 16:
                detector = cv2.FaceDetectorYN.create(model_path, "", (patch.shape[1], patch.shape[0]),
                                                     score_threshold=.5, nms_threshold=.3, top_k=20)
                _, faces = detector.detect(cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
                if faces is not None and len(faces):
                    face = max(faces, key=lambda f: f[2] * f[3])
                    point = ((x + face[0] + face[2] / 2.) / sx,
                             (y + face[1] + face[3] / 2.) / sy)
        except Exception:
            point = None
    if len(cache["faces"]) >= 24:
        cache["faces"].clear()
    cache["faces"][key] = point
    return point


def _resize_rgb(frame, width, height):
    from PIL import Image
    return np.asarray(Image.fromarray(frame).resize((max(1, width), max(1, height)), Image.Resampling.BILINEAR))


def _still_crop(frame, aspect, offset="Центр"):
    height, width = frame.shape[:2]
    crop_w, crop_h = min(width, int(height * aspect)), min(height, int(width / aspect))
    factor = .1 if offset == "Левее" else .9 if offset == "Правее" else .5
    x, y = int((width - crop_w) * factor), (height - crop_h) // 2
    return frame[y:y + max(1, crop_h), x:x + max(1, crop_w)]


def _center_square(frame):
    """Largest centred square of the source, matching the FFmpeg min(iw,ih) crop."""
    height, width = frame.shape[:2]
    size = min(width, height)
    x, y = (width - size) // 2, (height - size) // 2
    return frame[y:y + max(1, size), x:x + max(1, size)]


def _blur_rgb(frame, radius):
    from PIL import Image, ImageFilter
    return np.asarray(Image.fromarray(frame).filter(
        ImageFilter.GaussianBlur(radius=max(0.1, radius))))


def _darken_rgb(frame, amount):
    """Mirror of FFmpeg eq=brightness: subtract the same fraction of full scale."""
    shift = int(round(255 * abs(float(amount))))
    return np.clip(frame.astype(np.int16) - shift, 0, 255).astype(np.uint8)


def redraw_preview(cache, clip_format="9:16", layout_mode="Обычный кроп", crop_offset="Центр",
                   webcam_pos="Верхний левый угол", webcam_height_pct=30., webcam_zoom=1.35,
                   webcam_offset_x=0., webcam_offset_y=0., webcam_face_center=False, margin_v=420,
                   retention_style=None):
    """Only numpy/PIL and optional still-image YuNet: never open the source video."""
    canonical = _bridge.resolve("_canonical_layout_mode", lambda value: str(value or "").strip())
    layout_mode = canonical(layout_mode)
    if not cache or cache.get("frame") is None:
        return None, None, "👁 Выберите источник и нажмите «Проверить кадр».", cache
    frame = cache["frame"]
    src = cache["source_size"]
    target_w, target_h = _format_resolutions().get(clip_format, (1080, 1920))
    sx, sy = frame.shape[1] / src[0], frame.shape[0] / src[1]
    blur_square = layout_mode == LAYOUT_WEBCAM_SQUARE_BLUR and clip_format not in _wide_formats()
    center_blur = (layout_mode == LAYOUT_CENTER_16_9_BLUR
                   and clip_format not in _wide_formats())
    retention = (layout_mode == LAYOUT_RETENTION_RINGS
                 and clip_format not in _wide_formats())
    webcam_retention = (layout_mode == LAYOUT_WEBCAM_RETENTION_RINGS
                        and clip_format not in _wide_formats())
    use_webcam = (layout_mode in (LAYOUT_WEBCAM_TOP, LAYOUT_WEBCAM_SQUARE_BLUR)
                  and clip_format not in _wide_formats())
    split_height = _bridge.resolve("retention_split_height", None)
    if split_height is None:
        from moments.renderer import retention_split_height as split_height
    if webcam_retention:
        # the hybrid cuts the webcam for the full top zone, not for webcam_height_pct
        cam_block_h = split_height(target_h)[0]
        zone = webcam_base_box(src, webcam_pos, target_w, cam_block_h)
        box = webcam_crop_box(src, webcam_pos, target_w, cam_block_h, webcam_zoom,
                              webcam_offset_x, webcam_offset_y)
    else:
        zone, box = webcam_preview_geometry(src, clip_format, webcam_pos, webcam_height_pct,
                                            webcam_zoom, webcam_offset_x, webcam_offset_y)
    show_box = use_webcam or webcam_retention
    face = _bridge.resolve("_preview_face", _preview_face)(cache, zone) if show_box and webcam_face_center else None
    if face:
        if webcam_retention:
            zone = webcam_base_box(src, webcam_pos, target_w, cam_block_h)
            box = webcam_crop_box(src, webcam_pos, target_w, cam_block_h, webcam_zoom,
                                  webcam_offset_x, webcam_offset_y, face)
        else:
            zone, box = webcam_preview_geometry(src, clip_format, webcam_pos, webcam_height_pct,
                                                webcam_zoom, webcam_offset_x, webcam_offset_y, face)
    face_available = _bridge.resolve("face_detection_available", face_detection_available)
    if webcam_face_center and face is None and face_available():
        if use_webcam:
            use_webcam = False
        if webcam_retention:
            webcam_retention = False
            retention = True
        show_box = use_webcam
    def scaled(rect):
        return (round(rect[0] * sx), round(rect[1] * sy), max(1, round(rect[2] * sx)), max(1, round(rect[3] * sy)))
    canvas = draw_webcam_preview(frame, scaled(zone) if show_box else None,
                                 scaled(box) if show_box else None,
                                 (face[0] * sx, face[1] * sy) if face else None)
    height = 480
    width = max(1, round(height * target_w / target_h))
    if use_webcam and blur_square:
        cam_h = max(1, round(height * webcam_block_height(target_h, webcam_height_pct) / target_h))
        seam = max(1, round(height * SEPARATOR_HEIGHT / target_h))
        backdrop = _resize_rgb(_still_crop(frame, target_w / target_h), width, height)
        backdrop = _darken_rgb(_blur_rgb(backdrop, max(1, round(25 * height / target_h))),
                                abs(LAYOUT_BLUR_BRIGHTNESS))
        composition = backdrop.copy()
        x, y, w, h = scaled(box)
        camera = _resize_rgb(frame[y:y+h, x:x+w], width, cam_h)
        composition[0:cam_h, 0:width] = camera
        main_size = max(1, min(width, height - cam_h - seam))
        square = _resize_rgb(_center_square(frame), main_size, main_size)
        left = (width - main_size) // 2
        composition[cam_h + seam:cam_h + seam + main_size,
                    left:left + main_size] = square
    elif use_webcam:
        cam_h = max(1, round(height * webcam_block_height(target_h, webcam_height_pct) / target_h))
        seam = max(1, round(height * SEPARATOR_HEIGHT / target_h))
        main_h = max(1, height - cam_h - seam)
        x, y, w, h = scaled(box)
        camera = _resize_rgb(frame[y:y+h, x:x+w], width, cam_h)
        main_aspect = target_w / (target_h - webcam_block_height(target_h, webcam_height_pct) - SEPARATOR_HEIGHT)
        main = _resize_rgb(_still_crop(frame, main_aspect), width, main_h)
        separator = np.full((seam, width, 3), (15, 23, 42), dtype=np.uint8)
        composition = np.concatenate((camera, separator, main))
    elif center_blur:
        backdrop = _resize_rgb(_still_crop(frame, target_w / target_h), width, height)
        backdrop = _darken_rgb(_blur_rgb(backdrop, max(1, round(25 * height / target_h))),
                                abs(LAYOUT_BLUR_BRIGHTNESS))
        composition = backdrop.copy()
        main_h = max(2, int(round(width / LAYOUT_CENTER_ASPECT)))
        main_h -= main_h % 2
        fit_scale = min(width / frame.shape[1], main_h / frame.shape[0])
        fit_w = max(1, int(round(frame.shape[1] * fit_scale)))
        fit_h = max(1, int(round(frame.shape[0] * fit_scale)))
        fit = _resize_rgb(frame, fit_w, fit_h)
        top = max(0, (height - fit_h) // 2)
        left = max(0, (width - fit_w) // 2)
        composition[top:top + fit_h, left:left + fit_w] = fit
    elif webcam_retention:
        # Top zone is the cropped webcam, the lower zone is the retention game.
        main_h, _ret_h = split_height(target_h)
        main_prev = max(2, int(round(height * main_h / float(target_h))))
        seam = max(1, int(round(height * SEPARATOR_HEIGHT / float(target_h))))
        ret_prev = max(2, height - main_prev - seam)
        if ret_prev % 2:            # render_rings_still rounds the panel to even pixels
            main_prev += ret_prev % 2
            ret_prev -= ret_prev % 2
        x, y, w, h = scaled(box)
        top = _resize_rgb(frame[y:y+h, x:x+w], width, main_prev)
        separator = np.full((seam, width, 3), (15, 23, 42), dtype=np.uint8)
        rings = _bridge.resolve("render_rings_still", render_rings_still)
        style_key = _bridge.resolve("retention_style_key", retention_style_key)
        panel = rings(width, ret_prev, phase=0.7, seed=11,
                      style=style_key(retention_style))
        composition = np.concatenate((top, separator, panel))
    elif retention:
        # Top zone keeps the usual tracked crop; the lower zone is the retention game.
        main_h, _ret_h = split_height(target_h)
        main_prev = max(2, int(round(height * main_h / float(target_h))))
        seam = max(1, int(round(height * SEPARATOR_HEIGHT / float(target_h))))
        ret_prev = max(2, height - main_prev - seam)
        if ret_prev % 2:            # render_rings_still rounds the panel to even pixels
            main_prev += ret_prev % 2
            ret_prev -= ret_prev % 2
        top = _resize_rgb(_still_crop(frame, target_w / float(main_h), crop_offset),
                          width, main_prev)
        separator = np.full((seam, width, 3), (15, 23, 42), dtype=np.uint8)
        rings = _bridge.resolve("render_rings_still", render_rings_still)
        style_key = _bridge.resolve("retention_style_key", retention_style_key)
        panel = rings(width, ret_prev, phase=0.7, seed=11,
                      style=style_key(retention_style))
        composition = np.concatenate((top, separator, panel))
    elif clip_format == "16:9":
        composition = np.full((height, width, 3), (15, 23, 42), dtype=np.uint8)
        scale = min(width / frame.shape[1], height / frame.shape[0])
        fit = _resize_rgb(frame, round(frame.shape[1] * scale), round(frame.shape[0] * scale))
        y, x = (height - fit.shape[0]) // 2, (width - fit.shape[1]) // 2
        composition[y:y+fit.shape[0], x:x+fit.shape[1]] = fit
    else:
        composition = _resize_rgb(_still_crop(frame, target_w / target_h, crop_offset), width, height).copy()
    # Preview-only safe zone, never an overlay in the exported video.
    baseline = height - max(5, min(height - 10, round(float(margin_v) * height / 1920.)))
    _draw_rect(composition, (8, max(0, baseline - 30), width - 16, 30), PREVIEW_ZONE_COLOR, 1)
    format_mmss = _bridge.resolve("_format_mmss", None)
    if format_mmss is None:
        def format_mmss(value):
            total = max(0, int(round(float(value))))
            return "%02d:%02d" % (total // 60, total % 60)
    retention_bg_style = _bridge.resolve("RETENTION_BG_STYLE", "Видео из папки retention_bg/")
    styles = _bridge.resolve("RETENTION_STYLES", RETENTION_STYLES)
    style_key = _bridge.resolve("retention_style_key", retention_style_key)
    notes = ["кадр %s" % format_mmss(cache["second"]),
             "источник %d×%d" % src,
             "статическая схема; голубая рамка — safe-zone, не точный ASS/трекинг"]
    if use_webcam:
        notes.append("вебка сверху; рамка наведена на лицо" if face else "вебка сверху; рамка по смещениям")
        if blur_square:
            notes.append("1:1 (блюр): квадрат игры под вебкой, низ — размытый фон")
    elif center_blur:
        notes.append("16:9 (блюр): кадр по центру, фон размыт, низ — под субтитры")
    elif webcam_retention:
        style_label = (retention_bg_style
                       if str(retention_style or "").strip() == retention_bg_style
                       else styles[style_key(retention_style)])
        notes.append("вебка + залипалка «%s»: вебка сверху, панель снизу; субтитры — в верхней зоне"
                     % style_label)
    elif retention:
        style_label = (retention_bg_style
                       if str(retention_style or "").strip() == retention_bg_style
                       else styles[style_key(retention_style)])
        notes.append("залипалка «%s»: игра сверху, панель снизу; субтитры — в верхней зоне"
                     % style_label)
    else:
        notes.append("вебка сверху отключена для этой компоновки/кадра")
    if webcam_face_center and face is None:
        notes.append("лицо на стоп-кадре не найдено")
    if crop_offset == "Авто-трекинг" and not use_webcam:
        notes.append("основной кадр показан по центру; траектория определяется при рендере")
    return canvas, composition, "👁 " + "; ".join(notes), cache


def refresh_preview(video_file, local_path_input, preview_seconds, cache, *settings):
    loader = _bridge.resolve("load_preview_still", load_preview_still)
    cache, error = loader(video_file, local_path_input, preview_seconds, cache, force=True)
    if error:
        return None, None, error, None
    return redraw_preview(cache, *settings)


def invalidate_preview():
    return None, None, "👁 Источник/время изменены — нажмите «Проверить кадр».", None
