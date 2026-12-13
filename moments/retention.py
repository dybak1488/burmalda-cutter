"""Procedural «ball in neon rings» retention animation for Shorts/TikTok.

Frames are drawn with OpenCV when available and with Pillow otherwise, then piped as
rawvideo into FFmpeg. Encoding through FFmpeg keeps Windows builds without an OpenCV
H.264 codec working: only libx264 is required.

The animation never runs out: a ball bounces inside the smallest ring, escapes through
the rotating gap of each ring in turn and, once every ring is cleared, a fresh set is
spawned until the requested duration is filled.
"""

import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw

try:                     # OpenCV is optional: Pillow is enough for the fallback path
    import cv2
except Exception:        # pragma: no cover - depends on the local build
    cv2 = None

BG = (9, 13, 22)         # #090d16
BALL_COLOR = (0, 229, 255)
NEON = (
    (0, 229, 255),       # cyan
    (255, 64, 220),      # magenta
    (124, 255, 88),      # lime
    (255, 171, 64),      # amber
    (170, 120, 255),     # violet
    (255, 92, 92),       # coral
)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _ffmpeg(explicit=None):
    if explicit:
        return explicit
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local = os.path.join(root, "ffmpeg.exe")
    return local if os.path.isfile(local) else "ffmpeg"


def _even(value):
    value = max(2, int(value))
    return value - value % 2


def _shade(color, factor):
    return tuple(max(0, min(255, int(round(channel * factor)))) for channel in color)


def _make_rings(rng, min_dim):
    """5–6 concentric rings, each with its own radius, gap and rotation speed."""
    count = int(rng.integers(5, 7))
    base = min_dim * rng.uniform(0.15, 0.18)
    step = min_dim * rng.uniform(0.045, 0.055)
    rings = []
    for index in range(count):
        radius = base + step * index + rng.uniform(-1.0, 1.0)
        rings.append({
            "radius": max(8.0, radius),
            "gap_base": float(rng.uniform(0.0, 360.0)),
            "gap_width": float(rng.uniform(55.0, 70.0)),
            "speed": float(rng.uniform(12.0, 48.0) * (1 if rng.random() < 0.5 else -1)),
            "color": NEON[int(rng.integers(0, len(NEON)))],
            "gap_center": 0.0,
        })
    _advance_rings(rings, 0.0)
    return rings


def _advance_rings(rings, seconds):
    for ring in rings:
        ring["gap_center"] = (ring["gap_base"] + ring["speed"] * seconds) % 360.0


def _in_gap(angle, ring):
    half = ring["gap_width"] * 0.5
    return abs((angle - ring["gap_center"] + 180.0) % 360.0 - 180.0) <= half


def _reset_ball(ball, rng, cx, cy, min_dim):
    speed = min_dim * rng.uniform(0.18, 0.32)
    angle = rng.uniform(0.0, 2.0 * math.pi)
    ball["x"] = cx + math.cos(angle) * min_dim * 0.05
    ball["y"] = cy + math.sin(angle) * min_dim * 0.05
    ball["vx"] = math.cos(angle) * speed
    ball["vy"] = math.sin(angle) * speed


def _burst(ball, rng, color):
    sparks = []
    for _ in range(int(rng.integers(10, 16))):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        speed = rng.uniform(90.0, 320.0)
        life = float(rng.uniform(0.35, 0.7))
        sparks.append({
            "x": ball["x"], "y": ball["y"],
            "vx": math.cos(angle) * speed, "vy": math.sin(angle) * speed,
            "life": life, "total": life,
            "color": color,
        })
    return sparks


def _draw_cv2(width, height, cx, cy, rings, ball, trail, particles, ball_r):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    thickness = max(2, int(min(width, height) * 0.006))
    center = (int(round(cx)), int(round(cy)))
    for ring in rings:
        radius = max(2, int(round(ring["radius"])))
        start = (ring["gap_center"] + ring["gap_width"] * 0.5) % 360.0
        span = 360.0 - ring["gap_width"]
        cv2.ellipse(frame, center, (radius, radius), 0, start, start + span,
                    _shade(ring["color"], 0.35), thickness * 3, cv2.LINE_AA)
        cv2.ellipse(frame, center, (radius, radius), 0, start, start + span,
                    _shade(ring["color"], 0.95), thickness, cv2.LINE_AA)
    for index, (x, y) in enumerate(trail):
        fade = (index + 1.0) / max(1, len(trail))
        radius = max(1, int(round(ball_r * (0.30 + 0.45 * fade))))
        cv2.circle(frame, (int(round(x)), int(round(y))), radius,
                   _shade(BALL_COLOR, 0.12 + 0.45 * fade), -1, cv2.LINE_AA)
    for spark in particles:
        fade = max(0.0, spark["life"] / spark["total"])
        cv2.circle(frame, (int(round(spark["x"])), int(round(spark["y"]))),
                   max(1, int(round(ball_r * 0.18 * fade)) + 1),
                   _shade(spark["color"], 0.35 + 0.65 * fade), -1, cv2.LINE_AA)
    bx, by = int(round(ball["x"])), int(round(ball["y"]))
    cv2.circle(frame, (bx, by), int(round(ball_r * 2.4)), _shade(BALL_COLOR, 0.22),
               -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r * 1.55)), (130, 240, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r)), (255, 255, 255), -1, cv2.LINE_AA)
    return frame


def _draw_pil(width, height, cx, cy, rings, ball, trail, particles, ball_r):
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    thickness = max(2, int(min(width, height) * 0.006))
    for ring in rings:
        radius = max(2, int(round(ring["radius"])))
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        start = (ring["gap_center"] + ring["gap_width"] * 0.5) % 360.0
        end = start + 360.0 - ring["gap_width"]
        draw.arc(box, start, end, fill=_shade(ring["color"], 0.35), width=thickness * 3)
        draw.arc(box, start, end, fill=_shade(ring["color"], 0.95), width=thickness)
    for index, (x, y) in enumerate(trail):
        fade = (index + 1.0) / max(1, len(trail))
        radius = max(1.0, ball_r * (0.30 + 0.45 * fade))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     fill=_shade(BALL_COLOR, 0.12 + 0.45 * fade))
    for spark in particles:
        fade = max(0.0, spark["life"] / spark["total"])
        radius = max(1.0, ball_r * 0.18 * fade)
        draw.ellipse((spark["x"] - radius, spark["y"] - radius,
                      spark["x"] + radius, spark["y"] + radius),
                     fill=_shade(spark["color"], 0.35 + 0.65 * fade))
    bx, by = ball["x"], ball["y"]
    for factor, color in ((2.4, _shade(BALL_COLOR, 0.22)), (1.55, (130, 240, 255)),
                          (1.0, (255, 255, 255))):
        radius = ball_r * factor
        draw.ellipse((bx - radius, by - radius, bx + radius, by + radius), fill=color)
    return np.asarray(image)


def _draw_scene(width, height, cx, cy, rings, ball, trail, particles, ball_r):
    drawer = _draw_cv2 if cv2 is not None else _draw_pil
    return drawer(width, height, cx, cy, rings, ball, trail, particles, ball_r)


def render_rings_still(width, height, phase=0.0, seed=1):
    """One schematic frame for the UI preview (no physics, deterministic)."""
    width, height = _even(width), _even(height)
    rng = np.random.default_rng(seed)
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    rings = _make_rings(rng, min_dim)
    _advance_rings(rings, float(phase))
    ball_r = max(3.0, min_dim * 0.018)
    inner = rings[0]["radius"] if rings else min_dim * 0.2
    angle = rng.uniform(0.0, 2.0 * math.pi)
    distance = inner * rng.uniform(0.25, 0.55)
    ball = {"x": cx + math.cos(angle) * distance, "y": cy + math.sin(angle) * distance,
            "vx": 0.0, "vy": 0.0}
    return _draw_scene(width, height, cx, cy, rings, ball, [], [], ball_r)


def _simulate(width, height, frames, fps, rng):
    """Yield (rings, ball, trail, particles) for every frame."""
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    ball_r = max(3.0, min_dim * 0.018)
    gravity = min_dim * 0.9
    rings = _make_rings(rng, min_dim)
    ball = {"x": cx, "y": cy, "vx": 0.0, "vy": 0.0}
    _reset_ball(ball, rng, cx, cy, min_dim)
    trail = []
    particles = []
    dt = 1.0 / max(1, fps)
    substeps = 2

    for frame_index in range(frames):
        seconds = frame_index * dt
        _advance_rings(rings, seconds)
        for _ in range(substeps):
            step = dt / substeps
            ball["vy"] += gravity * step
            ball["x"] += ball["vx"] * step
            ball["y"] += ball["vy"] * step
            if not rings:
                continue
            dx, dy = ball["x"] - cx, ball["y"] - cy
            distance = math.hypot(dx, dy)
            limit = rings[0]["radius"] - ball_r
            if distance < limit or distance <= 0.0:
                continue
            angle = math.degrees(math.atan2(dy, dx)) % 360.0
            if _in_gap(angle, rings[0]):
                particles.extend(_burst(ball, rng, rings[0]["color"]))
                rings.pop(0)
                if not rings:
                    rings = _make_rings(rng, min_dim)
                    _reset_ball(ball, rng, cx, cy, min_dim)
                    # a new batch starts from the centre, not from the escape point
                    ball["x"], ball["y"] = cx, cy
            else:
                nx, ny = dx / distance, dy / distance
                ball["x"] = cx + nx * limit
                ball["y"] = cy + ny * limit
                normal_speed = ball["vx"] * nx + ball["vy"] * ny
                if normal_speed > 0.0:
                    ball["vx"] -= 2.0 * normal_speed * nx
                    ball["vy"] -= 2.0 * normal_speed * ny
                ball["vx"] *= 0.995
                ball["vy"] *= 0.995
        trail.append((ball["x"], ball["y"]))
        del trail[:-10]
        for spark in particles:
            spark["x"] += spark["vx"] * dt
            spark["y"] += spark["vy"] * dt
            spark["vy"] += gravity * 0.35 * dt
            spark["life"] -= dt
        particles = [spark for spark in particles if spark["life"] > 0.0]
        yield rings, ball, list(trail), particles, ball_r


def render_rings_retention(output_path: str, width: int, height: int, duration: float,
                           fps: int = 30, seed: int = None, ffmpeg_bin: str = None) -> str:
    """Render the retention animation into a silent H.264 MP4 and return its path."""
    width, height = _even(width), _even(height)
    fps = max(1, int(fps))
    frames = max(1, int(round(max(0.0, float(duration)) * fps)))
    rng = np.random.default_rng(seed)
    ffmpeg = _ffmpeg(ffmpeg_bin)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (width, height),
        "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", output_path,
    ]
    process = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    error = b""
    try:
        for rings, ball, trail, particles, ball_r in _simulate(width, height, frames, fps, rng):
            frame = _draw_scene(width, height, width / 2.0, height / 2.0,
                                rings, ball, trail, particles, ball_r)
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
        error = process.stderr.read()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg не смог закодировать залипалку: %s"
                               % error.decode("utf-8", "replace").strip()[:400])
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return output_path
