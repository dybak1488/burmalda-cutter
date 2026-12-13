"""Procedural «retention» animations for Shorts/TikTok.

Four styles share one renderer API:

``rings``       — a ball bouncing inside 5–6 rotating neon rings with gaps;
``tunnel``      — the ball eats 22–26 dense concentric rings from the inside out;
``countdown``   — one big ring and a bouncy counter that decrements on every wall hit;
``multiplier``  — falling balls bounce off 6–7 rotating arcs and split on x2/x3 chips.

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


# --- shared physics helpers -------------------------------------------------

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


def _make_tunnel(rng, min_dim):
    """22–26 thin rings: white/cyan in the centre, red/orange at the outside."""
    count = int(rng.integers(22, 27))
    inner = min_dim * rng.uniform(0.05, 0.07)
    outer = min_dim * rng.uniform(0.42, 0.47)
    step = (outer - inner) / max(1, count - 1)
    rings = []
    for index in range(count):
        position = index / float(max(1, count - 1))
        rings.append({
            "radius": inner + step * index,
            "gap_base": float(rng.uniform(0.0, 360.0)),
            "gap_width": float(rng.uniform(52.0, 58.0)),
            "speed": float(rng.uniform(16.0, 46.0)),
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
    return np.asarray(image)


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
              ring_scale=1.0, ball_color=BALL_COLOR):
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
              ring_scale=1.0, ball_color=BALL_COLOR):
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
    return np.asarray(image)


def _draw_rings_scene(width, height, cx, cy, rings, ball, trail, particles, ball_r,
                      ring_scale=1.0, ball_color=BALL_COLOR):
    drawer = _draw_cv2 if cv2 is not None else _draw_pil
    return drawer(width, height, cx, cy, rings, ball, trail, particles, ball_r,
                  ring_scale, ball_color)


# --- countdown --------------------------------------------------------------

def _make_countdown_ring(rng, min_dim):
    return {
        "radius": min_dim * 0.36,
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
                state["flashes"].append({
                    "x": ball["x"] + nx * state["ball_r"],
                    "y": ball["y"] + ny * state["ball_r"],
                    "life": 0.22, "total": 0.22, "color": ring["color"],
                })
                if state["count"] == 0:
                    state["particles"].extend(_burst(ball, rng, ring["color"]))
                    _reset_countdown_round(state, rng, cx, cy, min_dim)
        state["trail"].append((state["ball"]["x"], state["ball"]["y"]))
        del state["trail"][:-18]
        state["particles"] = _decay_particles(state["particles"], gravity, dt)
        for flash in state["flashes"]:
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
               int(min(width, height) * 0.34), (255, 255, 255), 0.34)
    for flash in state["flashes"]:
        fade = max(0.0, flash["life"] / flash["total"])
        cv2.circle(frame, (int(round(flash["x"])), int(round(flash["y"]))),
                   max(1, int(round(state["ball_r"] * 2.4 * fade))),
                   _shade(flash["color"], 0.4 + 0.6 * fade), -1, cv2.LINE_AA)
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
        spot = max(1.0, state["ball_r"] * 2.4 * fade)
        draw.ellipse((flash["x"] - spot, flash["y"] - spot,
                      flash["x"] + spot, flash["y"] + spot),
                     fill=_shade(flash["color"], 0.4 + 0.6 * fade))
    frame = np.asarray(image)
    frame = _draw_balls_pil(frame, state, width, height)
    return _draw_text(frame, str(state["count"]), (cx, cy),
                      int(min(width, height) * 0.34), (255, 255, 255), 0.34)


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
    return np.asarray(image)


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
    arc_count = int(rng.integers(6, 8))
    arcs = []
    for index in range(arc_count):
        arcs.append({
            "radius": min_dim * (0.13 + 0.042 * index),
            "span": 200.0,
            "start": float(rng.uniform(0.0, 360.0)),
            "speed": float(rng.uniform(10.0, 30.0) * (1 if rng.random() < 0.5 else -1)),
            "color": NEON[index % len(NEON)],
        })
    chip_radius = max(4.0, min_dim * 0.042)
    labels = ("x2", "x3", "x4")
    chip_count = int(rng.integers(3, 5))
    base_angle = rng.uniform(0.0, 360.0)
    multipliers = []
    for index in range(chip_count):
        # spread the chips around the circle so their labels never stack on top of each other
        chip = {
            "angle": (base_angle + index * 360.0 / chip_count
                      + rng.uniform(-22.0, 22.0)) % 360.0,
            "orbit": min_dim * (0.10 + 0.055 * (index % 3)) * rng.uniform(0.9, 1.1),
            "speed": float(rng.uniform(6.0, 16.0) * (1 if rng.random() < 0.5 else -1)),
            "label": labels[index % len(labels)],
            "radius": chip_radius,
            "color": NEON[(index + 1) % len(NEON)],
        }
        multipliers.append(_place_multiplier(chip, cx, cy))
    return arcs, multipliers


def _multiplier_ball(rng, width, height, min_dim, inside=False):
    radius = max(2.0, min_dim * 0.012) * rng.uniform(0.8, 1.35)
    if inside:
        y = float(rng.uniform(radius, height * 0.72))
    else:
        y = float(rng.uniform(-height * 0.5, 0.0))
    return {
        "x": float(rng.uniform(radius, max(radius + 1.0, width - radius))),
        "y": y,
        "vx": float(rng.uniform(-0.12, 0.12) * min_dim),
        "vy": float(rng.uniform(0.15, 0.35) * min_dim),
        "r": float(radius),
        "color": NEON[int(rng.integers(0, len(NEON)))],
        "last_split": -10.0,
    }


def _simulate_multiplier(width, height, frames, fps, rng):
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    arcs, multipliers = _make_multiplier_world(rng, width, height)
    balls = [_multiplier_ball(rng, width, height, min_dim) for _ in range(8)]
    gravity = min_dim * 1.6
    split_budget = {"x2": 1, "x3": 2, "x4": 3}
    dt = 1.0 / max(1, fps)
    spawn_timer = 0.0

    for frame_index in range(frames):
        seconds = frame_index * dt
        for arc in arcs:
            arc["start"] = (arc["start"] + arc["speed"] * dt) % 360.0
        for chip in multipliers:
            chip["angle"] = (chip["angle"] + chip["speed"] * dt) % 360.0
            _place_multiplier(chip, cx, cy)

        spawn_timer -= dt
        if spawn_timer <= 0.0 and len(balls) < 60:
            balls.append(_multiplier_ball(rng, width, height, min_dim))
            spawn_timer = 0.22

        new_balls = []
        for ball in list(balls):
            ball["vy"] += gravity * dt
            ball["x"] += ball["vx"] * dt
            ball["y"] += ball["vy"] * dt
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
                    if distance < arc["radius"]:
                        ball["x"] = cx + nx * (arc["radius"] - ball["r"])
                    else:
                        ball["x"] = cx + nx * (arc["radius"] + ball["r"])
                    ball["y"] = cy + ny * (arc["radius"] - ball["r"] if distance < arc["radius"]
                                           else arc["radius"] + ball["r"])
                    radial = ball["vx"] * nx + ball["vy"] * ny
                    if radial:
                        ball["vx"] -= 1.55 * radial * nx
                        ball["vy"] -= 1.55 * radial * ny
                    break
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
                if extra:
                    base = ball["r"] * 0.85
                    for step in range(extra):
                        spread = math.radians(28.0 * (step + 1) * (1 if step % 2 == 0 else -1))
                        new_balls.append({
                            "x": ball["x"], "y": ball["y"],
                            "vx": math.cos(direction + spread) * speed,
                            "vy": math.sin(direction + spread) * speed,
                            "r": max(2.0, base),
                            "color": NEON[int(rng.integers(0, len(NEON)))],
                            "last_split": seconds,
                        })
                ball["last_split"] = seconds
                ball["vx"] -= ball["vx"] * 0.5
                ball["vy"] = -abs(ball["vy"]) * 0.35 - min_dim * 0.05
            if ball["y"] - ball["r"] > height or ball["x"] < -width or ball["x"] > 2 * width:
                ball.update(_multiplier_ball(rng, width, height, min_dim))
                ball["last_split"] = seconds - 2.0
        balls.extend(new_balls)
        yield {"kind": "multiplier", "arcs": [dict(arc) for arc in arcs],
               "multipliers": [dict(chip) for chip in multipliers],
               "balls": [dict(ball) for ball in balls],
               "ball_r": max(2.0, min_dim * 0.012)}


def _draw_multiplier_cv2(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    thickness = max(1, int(min(width, height) * 0.008))
    center = (int(round(cx)), int(round(cy)))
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
        cv2.circle(frame, spot, max(2, int(round(chip["radius"]))),
                   _shade(chip["color"], 0.20), -1, cv2.LINE_AA)
        cv2.circle(frame, spot, max(2, int(round(chip["radius"]))),
                   _shade(chip["color"], 0.95), 2, cv2.LINE_AA)
    for ball in state["balls"]:
        radius = max(1, int(round(ball["r"])))
        spot = (int(round(ball["x"])), int(round(ball["y"])))
        cv2.circle(frame, spot, int(round(ball["r"] * 2.0)),
                   _shade(ball["color"], 0.22), -1, cv2.LINE_AA)
        cv2.circle(frame, spot, radius, _shade(ball["color"], 1.25), -1, cv2.LINE_AA)
    for chip in state["multipliers"]:
        _draw_text(frame, chip["label"], (chip["x"], chip["y"]),
                   int(chip["radius"] * 1.1), (255, 255, 255), 0.95)
    return frame


def _draw_multiplier_pil(width, height, cx, cy, state):
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    thickness = max(1, int(min(width, height) * 0.008))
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
                     fill=_shade(chip["color"], 0.20),
                     outline=_shade(chip["color"], 0.95), width=2)
    for ball in state["balls"]:
        radius = max(1.0, ball["r"])
        draw.ellipse((ball["x"] - radius * 2.0, ball["y"] - radius * 2.0,
                      ball["x"] + radius * 2.0, ball["y"] + radius * 2.0),
                     fill=_shade(ball["color"], 0.22))
        draw.ellipse((ball["x"] - radius, ball["y"] - radius,
                      ball["x"] + radius, ball["y"] + radius),
                     fill=_shade(ball["color"], 1.25))
    frame = np.asarray(image)
    for chip in state["multipliers"]:
        frame = _draw_text(frame, chip["label"], (chip["x"], chip["y"]),
                           int(chip["radius"] * 1.1), (255, 255, 255), 0.95)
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
        del trail[:-10]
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
                                 0.45 if state["kind"] == "tunnel" else 1.0)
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
