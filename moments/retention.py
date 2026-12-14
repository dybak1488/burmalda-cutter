"""Procedural «retention» animations for Shorts/TikTok.

Four styles share one renderer API:

``rings``       — a ball bouncing inside 5–6 rotating neon rings with gaps;
``tunnel``      — the ball eats 26–30 dense concentric rings from the inside out;
``countdown``   — one big arena ring and a bouncy counter that decrements on every hit;
``multiplier``  — balls trapped in a closed arena bounce off 7–8 arcs and split on
                  x2/x3/x4 chips; the right half of the arena is frosted glass.

Every style fills the whole panel: the outer radius is 90% of the shortest side
(``R_max = 0.45 * min(width, height)``), and the background is pure black.

Frames are drawn with OpenCV when available and with Pillow otherwise, then piped as
rawvideo into FFmpeg. Encoding through FFmpeg keeps Windows builds without an OpenCV
H.264 codec working: only libx264 is required.
"""

import math
import os
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:                     # OpenCV is optional: Pillow is enough for the fallback path
    import cv2
except Exception:        # pragma: no cover - depends on the local build
    cv2 = None

BG = (0, 0, 0)           # pure black, per the reference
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

RETENTION_STYLES = {
    "rings": "Шарик в кольцах (классика)",
    "tunnel": "Тоннель из 25 колец (пожиратель)",
    "countdown": "Счетчик отскоков (500 -> 0)",
    "multiplier": "Чаша дуг с множителями (x2 / x3)",
}
DEFAULT_RETENTION_STYLE = "rings"

TUNNEL_STOPS = ((255, 255, 255), (0, 229, 255), (255, 64, 220),
                (255, 92, 92), (255, 171, 64))


def retention_style_key(style) -> str:
    """Accepts either a registry key or the label shown in the UI."""
    text = str(style or "").strip()
    if text in RETENTION_STYLES:
        return text
    for key, label in RETENTION_STYLES.items():
        if text == label:
            return key
    return DEFAULT_RETENTION_STYLE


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


def _lerp_color(first, second, amount):
    return tuple(max(0, min(255, int(round(first[i] + (second[i] - first[i]) * amount))))
                 for i in range(3))


def _gradient(stops, position):
    position = min(1.0, max(0.0, float(position)))
    if len(stops) == 1:
        return tuple(stops[0])
    scaled = position * (len(stops) - 1)
    index = min(len(stops) - 2, int(scaled))
    return _lerp_color(stops[index], stops[index + 1], scaled - index)


def _max_radius(width, height):
    """Shared arena radius: the animation spans 90% of the shortest panel side."""
    return max(8.0, int(min(width, height) * 0.45))


# --- shared physics helpers -------------------------------------------------

def _make_rings(rng, min_dim):
    """5–6 concentric rings, each with its own radius, gap and rotation speed."""
    count = int(rng.integers(5, 7))
    r_max = min_dim * 0.45
    outer = r_max * rng.uniform(0.94, 1.0)
    base = outer * rng.uniform(0.34, 0.42)
    step = (outer - base) / max(1, count - 1)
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


def _make_tunnel(rng, min_dim):
    """26–30 dense thin rings filling R_max, with a spiralling gap offset."""
    count = int(rng.integers(26, 31))
    r_max = min_dim * 0.45
    inner = r_max * rng.uniform(0.14, 0.18)
    outer = r_max
    step = (outer - inner) / max(1, count - 1)
    spiral = float(rng.uniform(8.0, 14.0))       # degrees per ring -> spiral corridor
    gap_base = float(rng.uniform(0.0, 360.0))
    speed = float(rng.uniform(18.0, 40.0))       # one speed keeps the spiral aligned
    rings = []
    for index in range(count):
        position = index / float(max(1, count - 1))
        rings.append({
            "radius": inner + step * index,
            "gap_base": (gap_base + spiral * index) % 360.0,
            "gap_width": float(rng.uniform(50.0, 58.0)),
            "speed": speed,
            "color": _gradient(TUNNEL_STOPS, position),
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


def _decay_particles(particles, gravity, dt):
    for spark in particles:
        spark["x"] += spark["vx"] * dt
        spark["y"] += spark["vy"] * dt
        spark["vy"] += gravity * 0.35 * dt
        spark["life"] -= dt
    return [spark for spark in particles if spark["life"] > 0.0]


def _angle_in_arc(angle, start, span):
    return 0.0 <= (angle - start) % 360.0 <= span


# --- text labels ------------------------------------------------------------

FONT_CANDIDATES = ("arialbd.ttf", "arial.ttf", "Arial Bold.ttf",
                   "DejaVuSans-Bold.ttf", "DejaVuSans.ttf")


def _font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, max(8, int(size))), True
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=max(8, int(size))), True
    except (TypeError, AttributeError):
        return ImageFont.load_default(), False


@lru_cache(maxsize=128)
def _label_rgba(text, size, color):
    """RGBA numpy image of a label, upscaled even when only Pillow's bitmap font exists."""
    text = str(text)
    color = tuple(int(channel) for channel in color[:3])
    font, exact = _font(size)
    if not exact:                       # old Pillow: draw tiny, then scale to the requested size
        font = ImageFont.load_default()
    bbox = font.getbbox(text)
    width = max(1, int(bbox[2] - bbox[0]))
    height = max(1, int(bbox[3] - bbox[1]))
    image = Image.new("RGBA", (width + 8, height + 8), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((4 - bbox[0], 4 - bbox[1]), text, font=font,
                               fill=color + (255,))
    if not exact:
        target = max(8, int(size))
        scale = target / float(image.height)
        image = image.resize((max(1, int(round(image.width * scale))), target),
                             Image.LANCZOS)
    return np.array(image)


def _blit(frame, label, center, alpha=1.0):
    """Alpha-blend an RGBA label onto a uint8 RGB frame."""
    if label is None:
        return frame
    lh, lw = label.shape[:2]
    x0 = int(round(center[0] - lw / 2.0))
    y0 = int(round(center[1] - lh / 2.0))
    fh, fw = frame.shape[:2]
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(fw, x0 + lw), min(fh, y0 + lh)
    if xb <= xa or yb <= ya:
        return frame
    source = label[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32)
    opacity = (source[..., 3:4] / 255.0) * float(alpha)
    region = frame[ya:yb, xa:xb].astype(np.float32)
    frame[ya:yb, xa:xb] = np.clip(region * (1.0 - opacity) + source[..., :3] * opacity,
                                  0, 255).astype(np.uint8)
    return frame


def _draw_text(frame, text, center, size, color, alpha=1.0):
    return _blit(frame, _label_rgba(str(text), max(8, int(size)), tuple(color)),
                 center, alpha)


# --- rings / tunnel drawing -------------------------------------------------

def _draw_cv2(width, height, cx, cy, rings, ball, trail, particles, ball_r,
              ring_scale=1.0, ball_color=BALL_COLOR, teardrop=False):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    thickness = max(1, int(min(width, height) * 0.006 * ring_scale))
    center = (int(round(cx)), int(round(cy)))
    for ring in rings:
        radius = max(2, int(round(ring["radius"])))
        start = (ring["gap_center"] + ring["gap_width"] * 0.5) % 360.0
        span = 360.0 - ring["gap_width"]
        cv2.ellipse(frame, center, (radius, radius), 0, start, start + span,
                    _shade(ring["color"], 0.35), thickness * 3, cv2.LINE_AA)
        cv2.ellipse(frame, center, (radius, radius), 0, start, start + span,
                    _shade(ring["color"], 0.95), thickness, cv2.LINE_AA)
    if teardrop and len(trail) > 1:
        # bright droplet tail: thin at the start, thick and glowing near the ball
        points = [(int(round(x)), int(round(y))) for x, y in trail]
        for index in range(1, len(points)):
            fade = index / float(len(points))
            cv2.line(frame, points[index - 1], points[index],
                     _shade(ball_color, 0.10 + 0.55 * fade),
                     max(1, int(round(ball_r * (0.22 + 0.85 * fade)))),
                     cv2.LINE_AA)
        head = points[-1]
        cv2.circle(frame, head, max(1, int(round(ball_r * 1.9))),
                   _shade(ball_color, 0.35), -1, cv2.LINE_AA)
    else:
        for index, (x, y) in enumerate(trail):
            fade = (index + 1.0) / max(1, len(trail))
            radius = max(1, int(round(ball_r * (0.30 + 0.45 * fade))))
            cv2.circle(frame, (int(round(x)), int(round(y))), radius,
                       _shade(ball_color, 0.12 + 0.45 * fade), -1, cv2.LINE_AA)
    for spark in particles:
        fade = max(0.0, spark["life"] / spark["total"])
        cv2.circle(frame, (int(round(spark["x"])), int(round(spark["y"]))),
                   max(1, int(round(ball_r * 0.18 * fade)) + 1),
                   _shade(spark["color"], 0.35 + 0.65 * fade), -1, cv2.LINE_AA)
    bx, by = int(round(ball["x"])), int(round(ball["y"]))
    cv2.circle(frame, (bx, by), int(round(ball_r * 2.4)), _shade(ball_color, 0.22),
               -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r * 1.55)), (130, 240, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r)), (255, 255, 255), -1, cv2.LINE_AA)
    return frame


def _draw_pil(width, height, cx, cy, rings, ball, trail, particles, ball_r,
              ring_scale=1.0, ball_color=BALL_COLOR, teardrop=False):
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    thickness = max(1, int(min(width, height) * 0.006 * ring_scale))
    for ring in rings:
        radius = max(2, int(round(ring["radius"])))
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        start = (ring["gap_center"] + ring["gap_width"] * 0.5) % 360.0
        end = start + 360.0 - ring["gap_width"]
        draw.arc(box, start, end, fill=_shade(ring["color"], 0.35), width=thickness * 3)
        draw.arc(box, start, end, fill=_shade(ring["color"], 0.95), width=thickness)
    if teardrop and len(trail) > 1:
        points = [(float(x), float(y)) for x, y in trail]
        for index in range(1, len(points)):
            fade = index / float(len(points))
            draw.line([points[index - 1], points[index]],
                      fill=_shade(ball_color, 0.10 + 0.55 * fade),
                      width=max(1, int(round(ball_r * (0.22 + 0.85 * fade)))))
        head = points[-1]
        head_r = max(1.0, ball_r * 1.9)
        draw.ellipse((head[0] - head_r, head[1] - head_r,
                      head[0] + head_r, head[1] + head_r),
                     fill=_shade(ball_color, 0.35))
    else:
        for index, (x, y) in enumerate(trail):
            fade = (index + 1.0) / max(1, len(trail))
            radius = max(1.0, ball_r * (0.30 + 0.45 * fade))
            draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                         fill=_shade(ball_color, 0.12 + 0.45 * fade))
    for spark in particles:
        fade = max(0.0, spark["life"] / spark["total"])
        radius = max(1.0, ball_r * 0.18 * fade)
        draw.ellipse((spark["x"] - radius, spark["y"] - radius,
                      spark["x"] + radius, spark["y"] + radius),
                     fill=_shade(spark["color"], 0.35 + 0.65 * fade))
    bx, by = ball["x"], ball["y"]
    for factor, color in ((2.4, _shade(ball_color, 0.22)), (1.55, (130, 240, 255)),
                          (1.0, (255, 255, 255))):
        radius = ball_r * factor
        draw.ellipse((bx - radius, by - radius, bx + radius, by + radius), fill=color)
    return np.array(image)


def _draw_rings_scene(width, height, cx, cy, rings, ball, trail, particles, ball_r,
                      ring_scale=1.0, ball_color=BALL_COLOR, teardrop=False):
    drawer = _draw_cv2 if cv2 is not None else _draw_pil
    return drawer(width, height, cx, cy, rings, ball, trail, particles, ball_r,
                  ring_scale, ball_color, teardrop)


# --- countdown --------------------------------------------------------------

def _make_countdown_ring(rng, min_dim):
    return {
        "radius": min_dim * 0.45,          # R_max: the ring fills the whole panel
        "gap_base": float(rng.uniform(0.0, 360.0)),
        "gap_width": 35.0,
        "speed": float(rng.uniform(30.0, 60.0) * (1 if rng.random() < 0.5 else -1)),
        "color": NEON[int(rng.integers(0, len(NEON)))],
        "gap_center": 0.0,
    }


def _reset_countdown_round(state, rng, cx, cy, min_dim):
    state["ring"] = _make_countdown_ring(rng, min_dim)
    state["count"] = int(rng.integers(350, 501))
    state["ball_r"] = max(3.0, min_dim * 0.02)
    _reset_ball(state["ball"], rng, cx, cy, min_dim)
    state["trail"].clear()
    state["particles"].clear()
    state["flashes"].clear()
    state["contact"] = False
    state["speed_boost"] = 1.0
    state["color_index"] = 0


def _simulate_countdown(width, height, frames, fps, rng):
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    state = {"ball": {"x": cx, "y": cy, "vx": 0.0, "vy": 0.0},
             "trail": [], "particles": [], "flashes": []}
    _reset_countdown_round(state, rng, cx, cy, min_dim)
    gravity = min_dim * 0.9
    dt = 1.0 / max(1, fps)
    substeps = 2

    for frame_index in range(frames):
        seconds = frame_index * dt
        for _ in range(substeps):
            ring = state["ring"]
            _advance_rings([ring], seconds)
            ball = state["ball"]
            step = dt / substeps
            boost = state["speed_boost"]
            ball["vy"] += gravity * step
            ball["x"] += ball["vx"] * step * boost
            ball["y"] += ball["vy"] * step * boost
            dx, dy = ball["x"] - cx, ball["y"] - cy
            distance = math.hypot(dx, dy)
            limit = ring["radius"] - state["ball_r"]
            if distance < limit * 0.97 or distance <= 0.0:
                state["contact"] = False
                continue
            angle = math.degrees(math.atan2(dy, dx)) % 360.0
            if _in_gap(angle, ring):
                state["particles"].extend(_burst(ball, rng, ring["color"]))
                _reset_countdown_round(state, rng, cx, cy, min_dim)
                continue
            nx, ny = dx / distance, dy / distance
            ball["x"] = cx + nx * limit
            ball["y"] = cy + ny * limit
            normal = ball["vx"] * nx + ball["vy"] * ny
            if normal > 0.0:
                ball["vx"] -= 2.0 * normal * nx
                ball["vy"] -= 2.0 * normal * ny
            if not state["contact"]:
                state["contact"] = True
                state["count"] = max(0, state["count"] - 1)
                state["speed_boost"] = min(1.8, boost * 1.015)
                state["color_index"] = (state["color_index"] + 1) % len(NEON)
                # a handful of glowing dots left on the rim at the impact point
                impact_x = ball["x"] + nx * state["ball_r"]
                impact_y = ball["y"] + ny * state["ball_r"]
                tangent = math.atan2(ny, nx) + math.pi * 0.5
                for _ in range(int(rng.integers(6, 10))):
                    drift = rng.uniform(-1.0, 1.0) * rng.uniform(20.0, 90.0)
                    life = float(rng.uniform(0.35, 0.7))
                    state["flashes"].append({
                        "x": impact_x + rng.uniform(-2.0, 2.0),
                        "y": impact_y + rng.uniform(-2.0, 2.0),
                        "vx": math.cos(tangent) * drift,
                        "vy": math.sin(tangent) * drift,
                        "life": life, "total": life, "color": ring["color"],
                    })
                if state["count"] == 0:
                    state["particles"].extend(_burst(ball, rng, ring["color"]))
                    _reset_countdown_round(state, rng, cx, cy, min_dim)
        state["trail"].append((state["ball"]["x"], state["ball"]["y"]))
        del state["trail"][:-18]
        state["particles"] = _decay_particles(state["particles"], gravity, dt)
        for flash in state["flashes"]:
            flash["x"] += flash["vx"] * dt
            flash["y"] += flash["vy"] * dt
            flash["vx"] *= 0.96
            flash["vy"] *= 0.96
            flash["life"] -= dt
        state["flashes"] = [flash for flash in state["flashes"] if flash["life"] > 0.0]
        yield {"kind": "countdown", "ring": state["ring"],
               "ball": dict(state["ball"]), "trail": list(state["trail"]),
               "particles": list(state["particles"]), "flashes": list(state["flashes"]),
               "ball_r": state["ball_r"], "count": state["count"],
               "ball_color": NEON[state["color_index"]]}


def _draw_countdown_cv2(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    ring = state["ring"]
    radius = max(4, int(round(ring["radius"])))
    thickness = max(2, int(min(width, height) * 0.012))
    center = (int(round(cx)), int(round(cy)))
    start = (ring["gap_center"] + ring["gap_width"] * 0.5) % 360.0
    span = 360.0 - ring["gap_width"]
    cv2.ellipse(frame, center, (radius, radius), 0, start, start + span,
                _shade(ring["color"], 0.30), thickness * 3, cv2.LINE_AA)
    cv2.ellipse(frame, center, (radius, radius), 0, start, start + span,
                _shade(ring["color"], 0.95), thickness, cv2.LINE_AA)
    _draw_text(frame, str(state["count"]), (cx, cy),
               int(min(width, height) * 0.36), (255, 255, 255), 0.82)
    for flash in state["flashes"]:
        fade = max(0.0, flash["life"] / flash["total"])
        spot = (int(round(flash["x"])), int(round(flash["y"])))
        glow = max(1, int(round(state["ball_r"] * (0.55 + 0.65 * fade))))
        cv2.circle(frame, spot, glow, _shade(flash["color"], 0.35 + 0.35 * fade),
                   -1, cv2.LINE_AA)
        cv2.circle(frame, spot, max(1, int(round(glow * 0.45))),
                   _shade(flash["color"], 0.95 + 0.45 * fade), -1, cv2.LINE_AA)
    return _draw_balls_cv2(frame, state, cx, cy)


def _draw_countdown_pil(width, height, cx, cy, state):
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    ring = state["ring"]
    radius = max(4, int(round(ring["radius"])))
    thickness = max(2, int(min(width, height) * 0.012))
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    start = (ring["gap_center"] + ring["gap_width"] * 0.5) % 360.0
    end = start + 360.0 - ring["gap_width"]
    draw.arc(box, start, end, fill=_shade(ring["color"], 0.30), width=thickness * 3)
    draw.arc(box, start, end, fill=_shade(ring["color"], 0.95), width=thickness)
    for flash in state["flashes"]:
        fade = max(0.0, flash["life"] / flash["total"])
        glow = max(1.0, state["ball_r"] * (0.55 + 0.65 * fade))
        draw.ellipse((flash["x"] - glow, flash["y"] - glow,
                      flash["x"] + glow, flash["y"] + glow),
                     fill=_shade(flash["color"], 0.35 + 0.35 * fade))
        core = max(1.0, glow * 0.45)
        draw.ellipse((flash["x"] - core, flash["y"] - core,
                      flash["x"] + core, flash["y"] + core),
                     fill=_shade(flash["color"], 0.95 + 0.45 * fade))
    frame = np.array(image)
    frame = _draw_balls_pil(frame, state, width, height)
    return _draw_text(frame, str(state["count"]), (cx, cy),
                      int(min(width, height) * 0.36), (255, 255, 255), 0.82)


def _draw_balls_cv2(frame, state, cx, cy):
    ball_r = state["ball_r"]
    color = state.get("ball_color", BALL_COLOR)
    for index, (x, y) in enumerate(state["trail"]):
        fade = (index + 1.0) / max(1, len(state["trail"]))
        cv2.circle(frame, (int(round(x)), int(round(y))),
                   max(1, int(round(ball_r * (0.28 + 0.5 * fade)))),
                   _shade(color, 0.10 + 0.5 * fade), -1, cv2.LINE_AA)
    for spark in state["particles"]:
        fade = max(0.0, spark["life"] / spark["total"])
        cv2.circle(frame, (int(round(spark["x"])), int(round(spark["y"]))),
                   max(1, int(round(ball_r * 0.18 * fade)) + 1),
                   _shade(spark["color"], 0.35 + 0.65 * fade), -1, cv2.LINE_AA)
    ball = state["ball"]
    bx, by = int(round(ball["x"])), int(round(ball["y"]))
    cv2.circle(frame, (bx, by), int(round(ball_r * 2.4)), _shade(color, 0.22),
               -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r * 1.55)), (130, 240, 255),
               -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r)), (255, 255, 255), -1, cv2.LINE_AA)
    return frame


def _draw_balls_pil(frame, state, width, height):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    ball_r = state["ball_r"]
    color = state.get("ball_color", BALL_COLOR)
    for index, (x, y) in enumerate(state["trail"]):
        fade = (index + 1.0) / max(1, len(state["trail"]))
        radius = max(1.0, ball_r * (0.28 + 0.5 * fade))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     fill=_shade(color, 0.10 + 0.5 * fade))
    for spark in state["particles"]:
        fade = max(0.0, spark["life"] / spark["total"])
        radius = max(1.0, ball_r * 0.18 * fade)
        draw.ellipse((spark["x"] - radius, spark["y"] - radius,
                      spark["x"] + radius, spark["y"] + radius),
                     fill=_shade(spark["color"], 0.35 + 0.65 * fade))
    ball = state["ball"]
    bx, by = ball["x"], ball["y"]
    for factor, fill in ((2.4, _shade(color, 0.22)), (1.55, (130, 240, 255)),
                         (1.0, (255, 255, 255))):
        radius = ball_r * factor
        draw.ellipse((bx - radius, by - radius, bx + radius, by + radius), fill=fill)
    return np.array(image)


def _draw_countdown_scene(width, height, cx, cy, state):
    drawer = _draw_countdown_cv2 if cv2 is not None else _draw_countdown_pil
    return drawer(width, height, cx, cy, state)


# --- multiplier -------------------------------------------------------------

def _place_multiplier(chip, cx, cy):
    angle = math.radians(chip["angle"])
    chip["x"] = cx + math.cos(angle) * chip["orbit"]
    chip["y"] = cy + math.sin(angle) * chip["orbit"]
    return chip


def _make_multiplier_world(rng, width, height):
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    r_max = min_dim * 0.45
    arc_count = int(rng.integers(7, 9))
    base_gap = float(rng.uniform(0.0, 360.0))
    arcs = []
    for index in range(arc_count):
        position = index / float(max(1, arc_count - 1))
        arcs.append({
            "radius": r_max * (0.28 + 0.57 * position),
            "span": float(rng.uniform(200.0, 220.0)),
            "start": (base_gap + index * rng.uniform(-25.0, 25.0)) % 360.0,
            "speed": float(rng.uniform(8.0, 26.0) * (1 if rng.random() < 0.5 else -1)),
            "color": NEON[index % len(NEON)],
        })
    chip_radius = max(4.0, min_dim * 0.042)
    labels = ("x2", "x3", "x4")
    chip_count = int(rng.integers(3, 5))
    base_angle = float(rng.uniform(0.0, 360.0))
    multipliers = []
    for index in range(chip_count):
        # evenly spaced static chips in the central bowl: labels can never collide
        chip = {
            "angle": (base_angle + index * 360.0 / chip_count) % 360.0,
            "orbit": r_max * (0.42 + 0.07 * (index % 2)),
            "speed": 0.0,
            "label": labels[index % len(labels)],
            "radius": chip_radius,
            "color": NEON[(index + 1) % len(NEON)],
        }
        multipliers.append(_place_multiplier(chip, cx, cy))
    return arcs, multipliers


def _multiplier_ball(rng, width, height, min_dim, inside=False):
    """Spawn a ball inside the closed arena, near the top edge."""
    radius = max(2.0, min_dim * 0.012) * rng.uniform(0.8, 1.35)
    cx, cy = width / 2.0, height / 2.0
    r_max = min_dim * 0.45
    if inside:
        offset = r_max * rng.uniform(-0.25, 0.75)
    else:
        offset = r_max * rng.uniform(0.55, 0.92)
    y = cy - offset
    half = max(0.0, math.sqrt(max(0.0, r_max * r_max - offset * offset)) - radius)
    return {
        "x": cx + float(rng.uniform(-half, half)),
        "y": float(y),
        "vx": float(rng.uniform(-0.12, 0.12) * min_dim),
        "vy": float(rng.uniform(0.10, 0.30) * min_dim),
        "r": float(radius),
        "color": NEON[int(rng.integers(0, len(NEON)))],
        "last_split": -10.0,
    }


def _reflect_inside_arena(ball, cx, cy, r_max):
    """Hard outer boundary: reflect inward and snap onto the arena rim."""
    dx, dy = ball["x"] - cx, ball["y"] - cy
    distance = math.hypot(dx, dy)
    limit = r_max - ball["r"]
    if distance <= limit:
        return False
    if distance <= 1e-6:                       # degenerate: push straight down
        dx, dy, distance = 0.0, 1.0, 1.0
    nx, ny = dx / distance, dy / distance
    ball["x"] = cx + nx * limit
    ball["y"] = cy + ny * limit
    radial = ball["vx"] * nx + ball["vy"] * ny
    if radial > 0.0:
        ball["vx"] -= 2.0 * radial * nx
        ball["vy"] -= 2.0 * radial * ny
    ball["vx"] *= 0.995
    ball["vy"] *= 0.995
    return True


def _simulate_multiplier(width, height, frames, fps, rng):
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    r_max = min_dim * 0.45
    arcs, multipliers = _make_multiplier_world(rng, width, height)
    balls = [_multiplier_ball(rng, width, height, min_dim) for _ in range(8)]
    gravity = min_dim * 1.6
    split_budget = {"x2": 1, "x3": 2, "x4": 3}
    dt = 1.0 / max(1, fps)
    substeps = 2
    spawn_timer = 0.0

    for frame_index in range(frames):
        seconds = frame_index * dt
        for arc in arcs:
            arc["start"] = (arc["start"] + arc["speed"] * dt) % 360.0

        spawn_timer -= dt
        if spawn_timer <= 0.0 and len(balls) < 60:
            balls.append(_multiplier_ball(rng, width, height, min_dim))
            spawn_timer = 0.22

        new_balls = []
        step = dt / substeps
        for _ in range(substeps):
            for ball in list(balls):
                ball["vy"] += gravity * step
                ball["x"] += ball["vx"] * step
                ball["y"] += ball["vy"] * step
                dx, dy = ball["x"] - cx, ball["y"] - cy
                distance = math.hypot(dx, dy)
                if distance > 0.0:
                    angle = math.degrees(math.atan2(dy, dx)) % 360.0
                    for arc in arcs:
                        if not _angle_in_arc(angle, arc["start"], arc["span"]):
                            continue
                        if abs(distance - arc["radius"]) > ball["r"] + 1.0:
                            continue
                        nx, ny = dx / distance, dy / distance
                        inside_arc = distance < arc["radius"]
                        shell = arc["radius"] - ball["r"] if inside_arc else arc["radius"] + ball["r"]
                        ball["x"] = cx + nx * shell
                        ball["y"] = cy + ny * shell
                        radial = ball["vx"] * nx + ball["vy"] * ny
                        if radial:
                            ball["vx"] -= 1.55 * radial * nx
                            ball["vy"] -= 1.55 * radial * ny
                        break
                _reflect_inside_arena(ball, cx, cy, r_max)
            # chips split balls only after every ball was moved and clamped
            for ball in list(balls):
                for chip in multipliers:
                    reach = chip["radius"] + ball["r"]
                    if math.hypot(ball["x"] - chip["x"], ball["y"] - chip["y"]) > reach:
                        continue
                    if seconds - ball["last_split"] < 0.6:
                        continue
                    budget = max(0, 60 - len(balls) - len(new_balls))
                    extra = min(split_budget.get(chip["label"], 1), budget)
                    speed = max(1.0, math.hypot(ball["vx"], ball["vy"])) * 1.05
                    direction = math.atan2(ball["vy"], ball["vx"])
                    base = max(2.0, ball["r"] * 0.85)
                    for index in range(extra):
                        spread = math.radians(28.0 * (index + 1) * (1 if index % 2 == 0 else -1))
                        child = {
                            "x": ball["x"], "y": ball["y"],
                            "vx": math.cos(direction + spread) * speed,
                            "vy": math.sin(direction + spread) * speed,
                            "r": base,
                            "color": NEON[int(rng.integers(0, len(NEON)))],
                            "last_split": seconds,
                        }
                        _reflect_inside_arena(child, cx, cy, r_max)
                        new_balls.append(child)
                    ball["last_split"] = seconds
                    ball["vx"] -= ball["vx"] * 0.5
                    ball["vy"] = -abs(ball["vy"]) * 0.35 - min_dim * 0.05
            # safety net for non-finite coordinates only: the boundary keeps the rest in
            for ball in balls:
                if not (math.isfinite(ball["x"]) and math.isfinite(ball["y"])):
                    ball.update(_multiplier_ball(rng, width, height, min_dim))
                    ball["last_split"] = seconds - 2.0
                else:
                    _reflect_inside_arena(ball, cx, cy, r_max)
        balls.extend(new_balls)
        yield {"kind": "multiplier", "arcs": [dict(arc) for arc in arcs],
               "multipliers": [dict(chip) for chip in multipliers],
               "balls": [dict(ball) for ball in balls],
               "ball_r": max(2.0, min_dim * 0.012)}


@lru_cache(maxsize=16)
def _glass_layer(width, height):
    """Right half of the arena: frosted vertical gradient plus a lit centre edge."""
    cx, cy = width / 2.0, height / 2.0
    r_max = min(width, height) * 0.45
    dx = np.arange(width, dtype=np.float32)[None, :] - cx
    dy = np.arange(height, dtype=np.float32)[:, None] - cy
    inside = dx * dx + dy * dy <= r_max * r_max
    mask = inside & (dx >= 0.0)
    t = np.clip((dy + r_max) / (2.0 * max(1.0, r_max)), 0.0, 1.0)
    top = np.array((255.0, 70.0, 225.0), dtype=np.float32)    # pink-violet
    bottom = np.array((185.0, 255.0, 95.0), dtype=np.float32)  # lime-yellow
    color = top + (bottom - top) * t[..., None]
    alpha = 0.25 + 0.07 * t
    edge = inside & (np.abs(dx) <= max(1.0, min(width, height) * 0.002))
    color = np.where(edge[..., None], np.array((235.0, 240.0, 255.0), np.float32), color)
    alpha = np.where(edge, 0.34, alpha)
    active = (mask | edge)[..., None].astype(np.float32)
    return active, color.astype(np.float32), alpha[..., None].astype(np.float32)


def _apply_glass(frame):
    height, width = frame.shape[:2]
    cx, cy = width / 2.0, height / 2.0
    radius = min(width, height) * 0.45
    x0, x1 = max(0, int(cx)), min(width, int(cx + radius) + 1)
    y0, y1 = max(0, int(cy - radius)), min(height, int(cy + radius) + 1)
    active, color, alpha = _glass_layer(width, height)
    active = active[y0:y1, x0:x1]
    color = color[y0:y1, x0:x1]
    mix = active * alpha[y0:y1, x0:x1]
    base = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(base * (1.0 - mix) + color * mix,
                                  0, 255).astype(np.uint8)
    return frame


def _arena_segments(segments=96):
    step = 360.0 / segments
    for index in range(segments):
        position = index / float(max(1, segments - 1))
        yield index * step, index * step + step + 0.8, \
            _gradient(((170, 120, 255), (255, 64, 220)), position)


def _draw_arena_cv2(frame, cx, cy, radius, thickness):
    center = (int(round(cx)), int(round(cy)))
    for start, end, color in _arena_segments():
        cv2.ellipse(frame, center, (radius, radius), 0, start, end,
                    _shade(color, 0.35), thickness * 3, cv2.LINE_AA)
    for start, end, color in _arena_segments():
        cv2.ellipse(frame, center, (radius, radius), 0, start, end,
                    _shade(color, 0.95), thickness, cv2.LINE_AA)


def _draw_arena_pil(draw, cx, cy, radius, thickness):
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    for start, end, color in _arena_segments():
        draw.arc(box, start, end, fill=_shade(color, 0.35), width=thickness * 3)
    for start, end, color in _arena_segments():
        draw.arc(box, start, end, fill=_shade(color, 0.95), width=thickness)


def _draw_glossy_ball_cv2(frame, ball):
    radius = max(1, int(round(ball["r"])))
    spot = (int(round(ball["x"])), int(round(ball["y"])))
    base = ball["color"]
    cv2.circle(frame, spot, int(round(ball["r"] * 1.9)), _shade(base, 0.18),
               -1, cv2.LINE_AA)
    cv2.circle(frame, spot, radius, _shade(base, 0.92), -1, cv2.LINE_AA)
    cv2.circle(frame, spot, radius, _shade(base, 1.35), max(1, radius // 6),
               cv2.LINE_AA)
    highlight = (int(round(ball["x"] - ball["r"] * 0.32)),
                 int(round(ball["y"] - ball["r"] * 0.34)))
    cv2.circle(frame, highlight, max(1, int(round(ball["r"] * 0.34))),
               _shade(base, 1.7), -1, cv2.LINE_AA)


def _draw_glossy_ball_pil(draw, ball):
    radius = max(1.0, ball["r"])
    base = ball["color"]
    draw.ellipse((ball["x"] - radius * 1.9, ball["y"] - radius * 1.9,
                  ball["x"] + radius * 1.9, ball["y"] + radius * 1.9),
                 fill=_shade(base, 0.18))
    draw.ellipse((ball["x"] - radius, ball["y"] - radius,
                  ball["x"] + radius, ball["y"] + radius),
                 fill=_shade(base, 0.92),
                 outline=_shade(base, 1.35), width=max(1, int(radius // 6)))
    highlight = max(1.0, radius * 0.34)
    draw.ellipse((ball["x"] - radius * 0.32 - highlight,
                  ball["y"] - radius * 0.34 - highlight,
                  ball["x"] - radius * 0.32 + highlight,
                  ball["y"] - radius * 0.34 + highlight),
                 fill=_shade(base, 1.7))


def _draw_multiplier_cv2(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    frame = _apply_glass(frame)
    thickness = max(1, int(min(width, height) * 0.011))
    arena = _max_radius(width, height)
    center = (int(round(cx)), int(round(cy)))
    _draw_arena_cv2(frame, cx, cy, arena, thickness)
    for arc in state["arcs"]:
        radius = max(2, int(round(arc["radius"])))
        cv2.ellipse(frame, center, (radius, radius), 0, arc["start"],
                    arc["start"] + arc["span"], _shade(arc["color"], 0.26),
                    thickness * 3, cv2.LINE_AA)
        cv2.ellipse(frame, center, (radius, radius), 0, arc["start"],
                    arc["start"] + arc["span"], _shade(arc["color"], 0.95),
                    thickness, cv2.LINE_AA)
    for chip in state["multipliers"]:
        spot = (int(round(chip["x"])), int(round(chip["y"])))
        radius = max(2, int(round(chip["radius"])))
        cv2.circle(frame, spot, radius, _shade(chip["color"], 0.22), -1, cv2.LINE_AA)
        cv2.circle(frame, spot, radius, _shade(chip["color"], 0.95), 2, cv2.LINE_AA)
    for ball in state["balls"]:
        _draw_glossy_ball_cv2(frame, ball)
    for chip in state["multipliers"]:
        _draw_text(frame, chip["label"], (chip["x"], chip["y"]),
                   int(chip["radius"] * 1.25), (255, 255, 255), 0.95)
    return frame


def _draw_multiplier_pil(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    frame = _apply_glass(frame)
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    thickness = max(1, int(min(width, height) * 0.011))
    arena = _max_radius(width, height)
    _draw_arena_pil(draw, cx, cy, arena, thickness)
    for arc in state["arcs"]:
        radius = max(2, int(round(arc["radius"])))
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        draw.arc(box, arc["start"], arc["start"] + arc["span"],
                 fill=_shade(arc["color"], 0.26), width=thickness * 3)
        draw.arc(box, arc["start"], arc["start"] + arc["span"],
                 fill=_shade(arc["color"], 0.95), width=thickness)
    for chip in state["multipliers"]:
        radius = max(2.0, chip["radius"])
        draw.ellipse((chip["x"] - radius, chip["y"] - radius,
                      chip["x"] + radius, chip["y"] + radius),
                     fill=_shade(chip["color"], 0.22),
                     outline=_shade(chip["color"], 0.95), width=2)
    for ball in state["balls"]:
        _draw_glossy_ball_pil(draw, ball)
    frame = np.array(image)
    for chip in state["multipliers"]:
        frame = _draw_text(frame, chip["label"], (chip["x"], chip["y"]),
                           int(chip["radius"] * 1.25), (255, 255, 255), 0.95)
    return frame


def _draw_multiplier_scene(width, height, cx, cy, state):
    drawer = _draw_multiplier_cv2 if cv2 is not None else _draw_multiplier_pil
    return drawer(width, height, cx, cy, state)


# --- simulation (rings / tunnel) -------------------------------------------

def _simulate_loop(width, height, frames, fps, rng, make_rings, kind):
    """Yield state dicts for the classic rings and the tunnel styles."""
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    ball_r = max(3.0, min_dim * 0.018)
    gravity = min_dim * 0.9
    rings = make_rings(rng, min_dim)
    ball = {"x": cx, "y": cy, "vx": 0.0, "vy": 0.0}
    _reset_ball(ball, rng, cx, cy, min_dim)
    if kind == "tunnel":         # the tunnel starts from its very centre
        ball["x"], ball["y"] = cx, cy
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
                    rings = make_rings(rng, min_dim)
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
        del trail[:-(22 if kind == "tunnel" else 12)]
        particles = _decay_particles(particles, gravity, dt)
        yield {"kind": kind, "rings": list(rings), "ball": dict(ball),
               "trail": list(trail), "particles": list(particles), "ball_r": ball_r}


def _simulate(width, height, frames, fps, rng):
    return _simulate_loop(width, height, frames, fps, rng, _make_rings, "rings")


def _render_frame(state, width, height):
    cx, cy = width / 2.0, height / 2.0
    if state["kind"] in ("rings", "tunnel"):
        return _draw_rings_scene(width, height, cx, cy, state["rings"], state["ball"],
                                 state["trail"], state["particles"], state["ball_r"],
                                 0.45 if state["kind"] == "tunnel" else 1.0,
                                 teardrop=state["kind"] == "tunnel")
    if state["kind"] == "countdown":
        return _draw_countdown_scene(width, height, cx, cy, state)
    return _draw_multiplier_scene(width, height, cx, cy, state)


def _still_state(style, width, height, phase, seed):
    rng = np.random.default_rng(seed)
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    if style == "tunnel":
        rings = _make_tunnel(rng, min_dim)
        _advance_rings(rings, float(phase))
        ball_r = max(3.0, min_dim * 0.018)
        inner = rings[0]["radius"] if rings else min_dim * 0.1
        angle = rng.uniform(0.0, 2.0 * math.pi)
        distance = inner * rng.uniform(0.25, 0.55)
        ball = {"x": cx + math.cos(angle) * distance,
                "y": cy + math.sin(angle) * distance, "vx": 0.0, "vy": 0.0}
        return {"kind": "tunnel", "rings": rings, "ball": ball, "trail": [],
                "particles": [], "ball_r": ball_r}
    if style == "countdown":
        ring = _make_countdown_ring(rng, min_dim)
        _advance_rings([ring], float(phase))
        count = int(rng.integers(350, 501))
        ball_r = max(3.0, min_dim * 0.02)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        distance = ring["radius"] * rng.uniform(0.35, 0.7)
        ball = {"x": cx + math.cos(angle) * distance,
                "y": cy + math.sin(angle) * distance, "vx": 0.0, "vy": 0.0}
        trail = [(cx + math.cos(angle - 0.05 * step) * distance * (1.0 - 0.02 * step),
                  cy + math.sin(angle - 0.05 * step) * distance * (1.0 - 0.02 * step))
                 for step in range(1, 12)]
        return {"kind": "countdown", "ring": ring, "ball": ball, "trail": trail,
                "particles": [], "flashes": [], "ball_r": ball_r, "count": count,
                "ball_color": NEON[int(rng.integers(0, len(NEON)))]}
    if style == "multiplier":
        arcs, multipliers = _make_multiplier_world(rng, width, height)
        for arc in arcs:
            arc["start"] = (arc["start"] + arc["speed"] * float(phase)) % 360.0
        for chip in multipliers:
            chip["angle"] = (chip["angle"] + chip["speed"] * float(phase)) % 360.0
            _place_multiplier(chip, cx, cy)
        balls = [_multiplier_ball(rng, width, height, min_dim, inside=True)
                 for _ in range(8)]
        return {"kind": "multiplier", "arcs": arcs, "multipliers": multipliers,
                "balls": balls, "ball_r": max(2.0, min_dim * 0.012)}
    # classic rings
    rings = _make_rings(rng, min_dim)
    _advance_rings(rings, float(phase))
    ball_r = max(3.0, min_dim * 0.018)
    inner = rings[0]["radius"] if rings else min_dim * 0.2
    angle = rng.uniform(0.0, 2.0 * math.pi)
    distance = inner * rng.uniform(0.25, 0.55)
    ball = {"x": cx + math.cos(angle) * distance, "y": cy + math.sin(angle) * distance,
            "vx": 0.0, "vy": 0.0}
    return {"kind": "rings", "rings": rings, "ball": ball, "trail": [],
            "particles": [], "ball_r": ball_r}


def render_rings_still(width, height, phase=0.0, seed=1, style="rings"):
    """One schematic frame for the UI preview (no physics, deterministic)."""
    width, height = _even(width), _even(height)
    key = retention_style_key(style)
    return _render_frame(_still_state(key, width, height, phase, seed), width, height)


def render_rings_retention(output_path: str, width: int, height: int, duration: float,
                           fps: int = 30, seed: int = None, ffmpeg_bin: str = None,
                           style: str = "rings") -> str:
    """Render the retention animation into a silent H.264 MP4 and return its path."""
    width, height = _even(width), _even(height)
    key = retention_style_key(style)
    fps = max(1, int(fps))
    frames = max(1, int(round(max(0.0, float(duration)) * fps)))
    rng = np.random.default_rng(seed)
    if key == "tunnel":
        simulation = _simulate_loop(width, height, frames, fps, rng, _make_tunnel, "tunnel")
    elif key == "countdown":
        simulation = _simulate_countdown(width, height, frames, fps, rng)
    elif key == "multiplier":
        simulation = _simulate_multiplier(width, height, frames, fps, rng)
    else:
        simulation = _simulate(width, height, frames, fps, rng)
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
        for state in simulation:
            frame = _render_frame(state, width, height)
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
