"""Procedural «retention» animations for Shorts/TikTok.

Four styles share one renderer API:

``rings``       — a ball bouncing inside 5–6 rotating neon rings with gaps;
``tunnel``      — the ball eats 28–30 dense concentric rings from the inside out;
``countdown``   — a thick granular donut and a big counter (550 -> 0) that
                  decrements every time the ball bites a fresh piece of the wall;
``multiplier``  — balls trapped in a closed arena bounce off 6–7 warm arcs and
                  split on x3/x4/x5/x6 chips; a smooth stained-glass sheet covers
                  the right half and cracks, then falls away shard by shard.

Every style fills the whole panel: the outer radius is 90% of the shortest side
(``R_max = 0.45 * min(width, height)``), and the background is pure black.

Frames are rasterised on the GPU with ``moderngl`` (SDF primitives + HDR bloom)
when an OpenGL 3.3 context is available; OpenCV/Pillow renderers are the CPU
fallback.  The result is piped as rawvideo into FFmpeg, so only libx264 is needed.
"""

import math
import os
import subprocess
import threading
import time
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
    "tunnel": "Тоннель из 28 колец (пожиратель)",
    "countdown": "Счетчик отскоков (550 -> 0)",
    "multiplier": "Чаша дуг с множителями (x3 / x4 / x5 / x6)",
}
DEFAULT_RETENTION_STYLE = "rings"

RETENTION_FPS = 30
MAX_MULTIPLIER_BALLS = 28
MULTIPLIER_BOUNCE = 0.93
MULTIPLIER_ARC_COLORS = (
    (255, 201, 74),      # gold
    (255, 137, 66),      # orange
    (255, 96, 176),      # pink
    (211, 132, 255),     # lilac
    (255, 221, 128),     # warm light
    (255, 112, 96),      # coral
    (255, 168, 220),     # rose
)

# inner rings are white / icy cyan, outer ones burn red / coral
TUNNEL_STOPS = ((255, 255, 255), (150, 244, 255), (64, 210, 255),
                (255, 86, 150), (255, 62, 62), (255, 106, 82))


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


class RetentionCancelled(RuntimeError):
    """Raised when stop_event fires while rendering the retention animation."""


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
    """26–28 dense thin rings from 0.24 R_max to R_max with 42° slits."""
    count = int(rng.integers(26, 29))
    r_max = min_dim * 0.45
    inner = r_max * 0.24
    outer = r_max
    step = (outer - inner) / max(1, count - 1)
    spiral = 12.0                              # fixed 12° phase shift per ring
    gap_base = float(rng.uniform(0.0, 360.0))
    spin_dir = 1.0 if rng.random() < 0.5 else -1.0
    rings = []
    for index in range(count):
        position = index / float(max(1, count - 1))
        # inner rings spin faster than the outer ones, creating a living wave
        speed = (32.0 + (18.0 - 32.0) * position) * spin_dir
        rings.append({
            "radius": inner + step * index,
            "gap_base": (gap_base + spiral * index) % 360.0,
            "gap_width": 42.0,
            "speed": speed,
            "color": _gradient(TUNNEL_STOPS, position),
            "gap_center": 0.0,
        })
    _advance_rings(rings, 0.0)
    return rings


def _reverse_ring_spin(rings, seconds):
    """Flip every ring's direction without a visual jump in the slit positions."""
    for ring in rings:
        ring["speed"] = -ring["speed"]
        ring["gap_base"] = (ring["gap_center"] - ring["speed"] * seconds) % 360.0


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

COUNTDOWN_START = 550


def _make_countdown_ring(rng, min_dim):
    outer = min_dim * 0.45                      # R_max: the donut reaches the arena edge
    return {
        "outer": outer,
        "inner": outer * 0.48,                  # empty centre where the ball starts
        "radius": outer,                        # backwards-compatible alias
        "color": (150, 255, 120),               # bright acid green, like the reference
        "light": (235, 255, 220),
    }


def _countdown_mask(width, height, ring):
    """Boolean ring mask: True where the granular wall is still intact."""
    cx, cy = width / 2.0, height / 2.0
    yy, xx = np.ogrid[:height, :width]
    distance = np.hypot(xx - cx, yy - cy)
    mask = (distance >= ring["inner"]) & (distance <= ring["outer"])
    return np.ascontiguousarray(mask)


def _erase_countdown(mask, x, y, radius):
    """Erase a circular bite from the ring mask; returns how many pixels were eaten."""
    height, width = mask.shape[:2]
    x0 = max(0, int(math.floor(x - radius)))
    x1 = min(width, int(math.ceil(x + radius)) + 1)
    y0 = max(0, int(math.floor(y - radius)))
    y1 = min(height, int(math.ceil(y + radius)) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
    crop = mask[y0:y1, x0:x1]
    eaten = int(np.count_nonzero(crop & disk))
    crop[disk] = False
    return eaten


def _countdown_sparks(ball, rng, color):
    """8–10 short-lived bright sparks thrown away from the bite."""
    sparks = []
    for _ in range(int(rng.integers(8, 11))):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        speed = rng.uniform(70.0, 260.0)
        life = float(rng.uniform(0.25, 0.55))
        sparks.append({
            "x": ball["x"], "y": ball["y"],
            "vx": math.cos(angle) * speed, "vy": math.sin(angle) * speed,
            "life": life, "total": life, "color": color,
        })
    return sparks


def _reset_countdown_round(state, rng, cx, cy, min_dim):
    state["ring"] = _make_countdown_ring(rng, min_dim)
    state["count"] = COUNTDOWN_START
    state["ball_r"] = max(3.0, min_dim * 0.024)
    state["round_id"] = int(state.get("round_id", 0)) + 1
    state["cache_token"] = float(rng.random())
    state["mask"] = _countdown_mask(state["width"], state["height"], state["ring"])
    state["mask_revision"] = int(state.get("mask_revision", 0)) + 1
    state["mask_true"] = int(np.count_nonzero(state["mask"]))
    state["erased"] = []
    state["erased_new"] = []
    state["ball"].update({"x": cx, "y": cy, "vx": 0.0, "vy": 0.0})
    speed = min_dim * float(rng.uniform(0.62, 0.82))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    state["ball"]["vx"] = math.cos(angle) * speed
    state["ball"]["vy"] = math.sin(angle) * speed
    state["trail"].clear()
    state["particles"].clear()
    state["flashes"].clear()
    state["contact"] = False
    state["speed_boost"] = 1.0


def _simulate_countdown(width, height, frames, fps, rng):
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    state = {"width": width, "height": height,
             "ball": {"x": cx, "y": cy, "vx": 0.0, "vy": 0.0},
             "trail": [], "particles": [], "flashes": []}
    _reset_countdown_round(state, rng, cx, cy, min_dim)
    gravity = min_dim * 0.30
    dt = 1.0 / max(1, fps)
    substeps = 2

    for frame_index in range(frames):
        seconds = frame_index * dt
        for _ in range(substeps):
            ring = state["ring"]
            ball = state["ball"]
            step = dt / substeps
            boost = state["speed_boost"]
            ball["vy"] += gravity * step
            ball["x"] += ball["vx"] * step * boost
            ball["y"] += ball["vy"] * step * boost
            dx, dy = ball["x"] - cx, ball["y"] - cy
            distance = math.hypot(dx, dy)
            if distance <= 1e-6:
                continue
            nx, ny = dx / distance, dy / distance
            ball_r = state["ball_r"]
            inner_limit = ring["inner"] - ball_r
            outer_limit = ring["outer"] - ball_r

            if distance < inner_limit:
                state["contact"] = False
                continue

            # The ball first meets the inner wall of the donut. Find the mask byte
            # just in front of it: if that spot has already been eaten, the ball
            # slips through the hole and can reach the outer rim.
            probe = ring["inner"] + ball_r * 0.15
            px = int(round(cx + nx * probe))
            py = int(round(cy + ny * probe))
            solid = (0 <= px < width and 0 <= py < height and state["mask"][py, px])

            if distance >= inner_limit and solid and distance <= ring["inner"] + ball_r:
                ball["x"] = cx + nx * inner_limit
                ball["y"] = cy + ny * inner_limit
                normal = ball["vx"] * nx + ball["vy"] * ny
                if normal > 0.0:
                    ball["vx"] -= 2.0 * normal * nx
                    ball["vy"] -= 2.0 * normal * ny
                # a little random deflection keeps the bite pattern lively
                spin = math.radians(float(rng.uniform(-4.0, 4.0)))
                cos_a, sin_a = math.cos(spin), math.sin(spin)
                ball["vx"], ball["vy"] = (ball["vx"] * cos_a - ball["vy"] * sin_a,
                                           ball["vx"] * sin_a + ball["vy"] * cos_a)
                impact_x = cx + nx * ring["inner"]
                impact_y = cy + ny * ring["inner"]
                eaten = _erase_countdown(state["mask"], impact_x, impact_y,
                                         ball_r * 1.7)
                if eaten:
                    state["mask_true"] -= eaten
                    state["mask_revision"] += 1
                    state["count"] = max(0, state["count"] - 1)
                    state["speed_boost"] = min(1.8, boost * 1.01)
                    state["erased"].append((impact_x, impact_y, ball_r * 1.7))
                    state["erased_new"].append((impact_x, impact_y, ball_r * 1.7))
                    state["flashes"].extend(
                        _countdown_sparks(ball, rng, ring["color"]))
                    state["particles"].extend(
                        _countdown_sparks(ball, rng, ring["light"]))
                if state["count"] == 0:
                    _reset_countdown_round(state, rng, cx, cy, min_dim)
                continue

            # Outer wall of the donut is the hard boundary of the arena.
            if distance > outer_limit:
                ball["x"] = cx + nx * outer_limit
                ball["y"] = cy + ny * outer_limit
                normal = ball["vx"] * nx + ball["vy"] * ny
                if normal > 0.0:
                    ball["vx"] -= 2.0 * normal * nx
                    ball["vy"] -= 2.0 * normal * ny
                ball["vx"] *= 0.995
                ball["vy"] *= 0.995
        state["trail"].append((state["ball"]["x"], state["ball"]["y"]))
        del state["trail"][:-34]
        state["particles"] = _decay_particles(state["particles"], gravity, dt)
        for flash in state["flashes"]:
            flash["x"] += flash["vx"] * dt
            flash["y"] += flash["vy"] * dt
            flash["vx"] *= 0.95
            flash["vy"] *= 0.95
            flash["life"] -= dt
        state["flashes"] = [flash for flash in state["flashes"] if flash["life"] > 0.0]
        ring = state["ring"]
        coverage = (state["mask_true"] /
                    max(1.0, math.pi * (ring["outer"] ** 2 - ring["inner"] ** 2)))
        if coverage < 0.02:                    # the whole donut has been devoured
            _reset_countdown_round(state, rng, cx, cy, min_dim)
            ring = state["ring"]
        yield {"kind": "countdown", "ring": dict(ring),
               "ball": dict(state["ball"]), "trail": list(state["trail"]),
               "particles": list(state["particles"]), "flashes": list(state["flashes"]),
               "ball_r": state["ball_r"], "count": state["count"],
               "ball_color": (185, 245, 255),
               "mask": state["mask"], "mask_revision": state["mask_revision"],
               "mask_true": state["mask_true"], "ring_coverage": coverage,
               "round_id": state["round_id"],
               "erased": list(state["erased"]),
               "erased_new": list(state["erased_new"])}


@lru_cache(maxsize=8)
def _countdown_grain_texture(outer, color, light):
    """Dark granular donut: thousands of tiny glowing dots and tangential strokes."""
    outer = max(8, int(round(outer)))
    pad = 3
    size = outer * 2 + pad * 2
    center = size / 2.0
    inner = outer * 0.48
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    aa = 1.6
    yy, xx = np.ogrid[:size, :size]
    radius = np.hypot(xx - center, yy - center)
    ring_alpha = np.clip((radius - (inner - aa)) / (2 * aa), 0.0, 1.0) * \
        np.clip(((outer + aa) - radius) / (2 * aa), 0.0, 1.0)
    base = np.zeros((size, size, 4), dtype=np.uint8)
    base[..., 0] = 0
    base[..., 1] = 24
    base[..., 2] = 8
    base[..., 3] = (ring_alpha * 150).astype(np.uint8)
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(7)
    green = np.array(color, dtype=np.float32)
    bright = np.array(light, dtype=np.float32)
    for _ in range(9000):
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        rr = float(inner + (outer - inner) * rng.uniform(0.02, 0.98))
        x = center + math.cos(angle) * rr
        y = center + math.sin(angle) * rr
        mix = float(rng.uniform(0.0, 1.0)) ** 2.2
        shade = tuple(int(v) for v in np.clip(green * (1 - mix) + bright * mix, 0, 255))
        dot = 0.7 + float(rng.uniform(0.0, 1.2))
        draw.ellipse((x - dot, y - dot, x + dot, y + dot),
                     fill=shade + (int(rng.uniform(150, 255)),))
    for _ in range(2400):                      # short tangential scratches
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        rr = float(inner + (outer - inner) * rng.uniform(0.02, 0.98))
        length = float(rng.uniform(2.0, 7.0))
        x0 = center + math.cos(angle) * rr
        y0 = center + math.sin(angle) * rr
        tangent = angle + math.pi * 0.5
        x1 = x0 + math.cos(tangent) * length
        y1 = y0 + math.sin(tangent) * length
        shade = tuple(int(v) for v in green * float(rng.uniform(0.75, 1.25)))
        draw.line([(x0, y0), (x1, y1)], fill=shade + (210,), width=1)
    # trim the square back to a tight transparent-safe bbox
    return np.array(image)


_COUNTDOWN_IMAGE_CACHE = {}


def _countdown_ring_rgba(width, height, cx, cy, state):
    """Grain texture masked by the live erosion mask, cropped to the donut bbox."""
    ring = state["ring"]
    outer = int(round(ring["outer"]))
    x0 = max(0, int(cx - outer) - 3)
    y0 = max(0, int(cy - outer) - 3)
    x1 = min(width, int(cx + outer) + 4)
    y1 = min(height, int(cy + outer) + 4)
    if x1 <= x0 or y1 <= y0:
        return None, (0, 0)
    grain = _countdown_grain_texture(float(outer), tuple(ring["color"]),
                                     tuple(ring["light"]))
    gx0 = max(0, x0 - int(cx - outer) + 3)
    gy0 = max(0, y0 - int(cy - outer) + 3)
    gw, gh = x1 - x0, y1 - y0
    crop = grain[gy0:gy0 + gh, gx0:gx0 + gw]
    if crop.shape[0] != gh or crop.shape[1] != gw:
        padded = np.zeros((gh, gw, 4), dtype=np.uint8)
        padded[:crop.shape[0], :crop.shape[1]] = crop
        crop = padded
    key = (width, height, state.get("cache_token"),
           state.get("round_id"), state.get("mask_revision"))
    cached = _COUNTDOWN_IMAGE_CACHE.get(key)
    if cached is not None:
        return cached, (x0, y0)
    mask = state.get("mask")
    if mask is None:
        mask_crop = np.ones((gh, gw), dtype=np.uint8) * 255
    else:
        mask_crop = (mask[y0:y1, x0:x1].astype(np.uint8) * 255)
    image = crop.copy()
    image[..., 3] = (image[..., 3].astype(np.uint16) * mask_crop // 255).astype(np.uint8)
    if len(_COUNTDOWN_IMAGE_CACHE) > 4:
        _COUNTDOWN_IMAGE_CACHE.clear()
    _COUNTDOWN_IMAGE_CACHE[key] = image
    return image, (x0, y0)


def _composite_rgba(frame, rgba, origin):
    if rgba is None:
        return frame
    x0, y0 = origin
    h, w = rgba.shape[:2]
    x1, y1 = min(frame.shape[1], x0 + w), min(frame.shape[0], y0 + h)
    if x1 <= x0 or y1 <= y0:
        return frame
    layer = rgba[:y1 - y0, :x1 - x0].astype(np.float32)
    alpha = layer[..., 3:4] / 255.0
    base = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(
        base * (1.0 - alpha) + layer[..., :3] * alpha, 0, 255).astype(np.uint8)
    return frame


def _draw_countdown_effects_cv2(frame, state, teardrop=True):
    ball_r = state["ball_r"]
    color = state.get("ball_color", (185, 245, 255))
    trail = state["trail"]
    if teardrop and len(trail) > 1:
        points = [(int(round(x)), int(round(y))) for x, y in trail]
        for index in range(1, len(points)):
            fade = index / float(len(points))
            cv2.line(frame, points[index - 1], points[index],
                     _shade(color, 0.10 + 0.62 * fade),
                     max(1, int(round(ball_r * (0.18 + 0.9 * fade)))),
                     cv2.LINE_AA)
        head = points[-1]
        cv2.circle(frame, head, max(1, int(round(ball_r * 2.1))),
                   _shade(color, 0.4), -1, cv2.LINE_AA)
    for spark in state.get("flashes", ()):
        fade = max(0.0, spark["life"] / spark["total"])
        spot = (int(round(spark["x"])), int(round(spark["y"])))
        glow = max(1, int(round(ball_r * (0.5 + 0.8 * fade))))
        cv2.circle(frame, spot, glow, _shade(spark["color"], 0.25 + 0.4 * fade),
                   -1, cv2.LINE_AA)
        cv2.circle(frame, spot, max(1, int(round(glow * 0.4))),
                   _shade(spark["color"], 1.1), -1, cv2.LINE_AA)
    for spark in state["particles"]:
        fade = max(0.0, spark["life"] / spark["total"])
        cv2.circle(frame, (int(round(spark["x"])), int(round(spark["y"]))),
                   max(1, int(round(ball_r * 0.16 * fade)) + 1),
                   _shade(spark["color"], 0.35 + 0.65 * fade), -1, cv2.LINE_AA)
    ball = state["ball"]
    bx, by = int(round(ball["x"])), int(round(ball["y"]))
    cv2.circle(frame, (bx, by), int(round(ball_r * 2.6)), _shade(color, 0.20),
               -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r * 1.5)), (150, 245, 255),
               -1, cv2.LINE_AA)
    cv2.circle(frame, (bx, by), int(round(ball_r)), (255, 255, 255), -1, cv2.LINE_AA)
    return frame


def _draw_countdown_effects_pil(draw, state, teardrop=True):
    ball_r = state["ball_r"]
    color = state.get("ball_color", (185, 245, 255))
    trail = state["trail"]
    if teardrop and len(trail) > 1:
        points = [(float(x), float(y)) for x, y in trail]
        for index in range(1, len(points)):
            fade = index / float(len(points))
            draw.line([points[index - 1], points[index]],
                      fill=_shade(color, 0.10 + 0.62 * fade),
                      width=max(1, int(round(ball_r * (0.18 + 0.9 * fade)))))
        head = points[-1]
        head_r = max(1.0, ball_r * 2.1)
        draw.ellipse((head[0] - head_r, head[1] - head_r,
                      head[0] + head_r, head[1] + head_r),
                     fill=_shade(color, 0.4))
    for spark in state.get("flashes", ()):
        fade = max(0.0, spark["life"] / spark["total"])
        glow = max(1.0, ball_r * (0.5 + 0.8 * fade))
        draw.ellipse((spark["x"] - glow, spark["y"] - glow,
                      spark["x"] + glow, spark["y"] + glow),
                     fill=_shade(spark["color"], 0.25 + 0.4 * fade))
        core = max(1.0, glow * 0.4)
        draw.ellipse((spark["x"] - core, spark["y"] - core,
                      spark["x"] + core, spark["y"] + core),
                     fill=_shade(spark["color"], 1.1))
    for spark in state["particles"]:
        fade = max(0.0, spark["life"] / spark["total"])
        radius = max(1.0, ball_r * 0.16 * fade)
        draw.ellipse((spark["x"] - radius, spark["y"] - radius,
                      spark["x"] + radius, spark["y"] + radius),
                     fill=_shade(spark["color"], 0.35 + 0.65 * fade))
    ball = state["ball"]
    bx, by = ball["x"], ball["y"]
    for factor, fill in ((2.6, _shade(color, 0.20)), (1.5, (150, 245, 255)),
                         (1.0, (255, 255, 255))):
        radius = ball_r * factor
        draw.ellipse((bx - radius, by - radius, bx + radius, by + radius), fill=fill)


def _draw_countdown_cv2(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    rgba, origin = _countdown_ring_rgba(width, height, cx, cy, state)
    frame = _composite_rgba(frame, rgba, origin)
    _draw_text(frame, str(state["count"]), (cx, cy),
               int(min(width, height) * 0.30), (255, 255, 255), 1.0)
    return _draw_countdown_effects_cv2(frame, state)


def _draw_countdown_pil(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    rgba, origin = _countdown_ring_rgba(width, height, cx, cy, state)
    frame = _composite_rgba(frame, rgba, origin)
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    _draw_countdown_effects_pil(draw, state)
    frame = np.array(image)
    return _draw_text(frame, str(state["count"]), (cx, cy),
                      int(min(width, height) * 0.30), (255, 255, 255), 1.0)


def _draw_countdown_scene(width, height, cx, cy, state):
    drawer = _draw_countdown_cv2 if cv2 is not None else _draw_countdown_pil
    return drawer(width, height, cx, cy, state)


# --- multiplier -------------------------------------------------------------

def _place_multiplier(chip, cx, cy):
    angle = math.radians(chip["angle"])
    chip["x"] = cx + math.cos(angle) * chip["orbit"]
    chip["y"] = cy + math.sin(angle) * chip["orbit"]
    return chip


GLASS_TOP = (255, 70, 225)       # pink-violet at the top of the sheet
GLASS_BOTTOM = (185, 255, 95)    # lime-yellow at the bottom


def _glass_color_at(y, cy, r_max):
    position = (y - (cy - r_max)) / (2.0 * max(1.0, r_max))
    return _lerp_color(GLASS_TOP, GLASS_BOTTOM, min(1.0, max(0.0, position)))


def _make_glass(rng, width, height):
    """Right half of the arena as a hidden stained-glass grid of 30–35 shards."""
    cx, cy = width / 2.0, height / 2.0
    r_max = min(width, height) * 0.45
    variant = int(rng.integers(0, 3))
    rings, sectors = ((4, 8), (5, 6), (5, 7))[variant]   # 32 / 30 / 35 shards
    # Shared jittered nodes: neighbouring shards stay gap-free, like cracked glass.
    nodes = [[(cx, cy) for _ in range(sectors + 1)]]
    for ring in range(1, rings + 1):
        row = []
        base_radius = r_max * ring / rings
        for sector in range(sectors + 1):
            angle = math.radians(-90.0 + 180.0 * sector / sectors)
            radius = base_radius
            if ring < rings:                   # the outer rim stays exactly at R_max
                radius = base_radius * (1.0 + float(rng.uniform(-0.03, 0.03)))
            if 0 < sector < sectors:
                angle += math.radians(float(rng.uniform(-2.0, 2.0)))
            row.append((cx + math.cos(angle) * radius,
                        cy + math.sin(angle) * radius))
        nodes.append(row)
    glass = []
    for band in range(rings):
        for sector in range(sectors):
            if band == 0:                      # innermost fan is a triangle at the centre
                polygon = [nodes[0][0], nodes[1][sector + 1], nodes[1][sector]]
            else:
                polygon = [nodes[band][sector], nodes[band][sector + 1],
                           nodes[band + 1][sector + 1], nodes[band + 1][sector]]
            origin_x = sum(point[0] for point in polygon) / len(polygon)
            origin_y = sum(point[1] for point in polygon) / len(polygon)
            local = [(point[0] - origin_x, point[1] - origin_y) for point in polygon]
            area = 0.0
            for index in range(len(local)):
                x1, y1 = local[index]
                x2, y2 = local[(index + 1) % len(local)]
                area += x1 * y2 - x2 * y1
            glass.append({
                "origin": (origin_x, origin_y),
                "points": polygon,
                "local": local,
                "hit_r": max(math.hypot(px, py) for px, py in local) + 2.0,
                "area": abs(area) * 0.5,
                "fill": _glass_color_at(origin_y, cy, r_max),
                "alpha": 0.35,
                "state": "intact",
                "cracks": [],
                "last_hit": -10.0,
                "x": origin_x, "y": origin_y,
                "vx": 0.0, "vy": 0.0,
                "angle": 0.0, "spin": 0.0, "fade": 1.0,
            })
    return glass


def _make_cracks(rng, local):
    """2–4 jagged web lines from the impact centre to the shard edges."""
    scale = max(2.0, max(math.hypot(px, py) for px, py in local))
    cracks = []
    for _ in range(int(rng.integers(2, 5))):
        target = local[int(rng.integers(0, len(local)))]
        steps = int(rng.integers(2, 4))
        line = [(0.0, 0.0)]
        for step in range(1, steps + 1):
            amount = step / float(steps)
            line.append((target[0] * amount + float(rng.uniform(-0.12, 0.12)) * scale,
                         target[1] * amount + float(rng.uniform(-0.12, 0.12)) * scale))
        cracks.append(line)
    return cracks


def _point_in_polygon(x, y, points):
    inside = False
    count = len(points)
    for index in range(count):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % count]
        if (y1 > y) != (y2 > y):
            cross_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < cross_x:
                inside = not inside
    return inside


def _hit_glass_fragment(fragment, ball, rng, min_dim, seconds):
    """First hit cracks a shard, the second hit detaches it."""
    if fragment["state"] == "intact":
        fragment["state"] = "cracked"
        fragment["cracks"] = _make_cracks(rng, fragment["local"])
        fragment["last_hit"] = seconds
        return "cracked"
    if fragment["state"] == "cracked":
        fragment["state"] = "falling"
        fragment["last_hit"] = seconds
        fragment["x"], fragment["y"] = fragment["origin"]
        fragment["vx"] = ball["vx"] * 0.18 + float(rng.uniform(-0.04, 0.04)) * min_dim
        fragment["vy"] = max(min_dim * 0.08,
                             abs(ball["vy"]) * 0.25 + float(rng.uniform(0.02, 0.10)) * min_dim)
        fragment["spin"] = float(rng.uniform(-110.0, 110.0))
        fragment["angle"] = 0.0
        fragment["fade"] = 1.0
        return "falling"
    return None


def _glass_broken_ratio(glass):
    """Share of the sheet area that has already detached (inner shards are small)."""
    if not glass:
        return 0.0
    total = sum(fragment["area"] for fragment in glass)
    if total <= 0.0:
        return 0.0
    broken = sum(fragment["area"] for fragment in glass
                 if fragment["state"] in ("falling", "gone"))
    return broken / total


def _copy_glass(glass):
    copied = []
    for fragment in glass:
        item = dict(fragment)
        item["origin"] = tuple(fragment["origin"])
        item["points"] = list(fragment["points"])
        item["local"] = list(fragment["local"])
        item["cracks"] = [list(line) for line in fragment["cracks"]]
        copied.append(item)
    return copied


def _make_multiplier_world(rng, width, height):
    """Six lower bowl arcs, a bottom x3 pickup and a right-hand x3–x6 ladder."""
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    r_max = min_dim * 0.45
    # 6 concentric half-rings, open at the top (195° bowl), 0.11 R_max corridors
    arcs = []
    for index in range(6):
        position = index / 5.0
        arcs.append({
            "radius": r_max * (0.24 + 0.58 * position),
            "span": 195.0,
            "start": 352.5,
            "speed": 0.0,
            "color": MULTIPLIER_ARC_COLORS[index % len(MULTIPLIER_ARC_COLORS)],
        })
    chip_radius = max(4.0, min_dim * 0.040)

    def chip_at(x, y, label, color, hidden, push, hit_pad=0.0):
        offset_x, offset_y = x - cx, y - cy
        return {
            "x": float(x), "y": float(y),
            "angle": math.degrees(math.atan2(offset_y, offset_x)) % 360.0,
            "orbit": math.hypot(offset_x, offset_y), "speed": 0.0,
            "label": label, "radius": chip_radius, "color": color,
            "hidden": hidden, "revealed": not hidden, "push": push,
            "hit_pad": hit_pad, "charges": 6, "max_charges": 6,
        }

    multipliers = [
        # the first pickup: bottom-right, reached by the outer channel roll
        chip_at(cx + r_max * 0.08, cy + r_max * 0.65, "x3",
                (255, 214, 102), False, 225.0, hit_pad=r_max * 0.20),
        # the ladder behind the stained glass in the right half
        chip_at(cx + r_max * 0.30, cy + r_max * 0.34, "x3",
                (255, 168, 96), True, 225.0, hit_pad=r_max * 0.08),
        chip_at(cx + r_max * 0.44, cy + r_max * 0.10, "x4",
                (255, 132, 202), True, 225.0, hit_pad=r_max * 0.08),
        chip_at(cx + r_max * 0.55, cy - r_max * 0.16, "x5",
                (198, 240, 118), True, 225.0, hit_pad=r_max * 0.08),
        chip_at(cx + r_max * 0.65, cy - r_max * 0.36, "x6",
                (150, 236, 255), True, 225.0, hit_pad=r_max * 0.08),
    ]
    glass = _make_glass(rng, width, height)
    return arcs, multipliers, glass


def _chip_is_covered(chip, glass):
    """True while an attached shard still hides a bonus multiplier."""
    for fragment in glass:
        if fragment["state"] not in ("intact", "cracked"):
            continue
        if _point_in_polygon(chip["x"], chip["y"], fragment["points"]):
            return True
    return False


def _multiplier_ball(rng, width, height, min_dim, inside=False):
    """The single hero ball enters at the left edge of the outer channel."""
    radius = max(2.5, min_dim * 0.015) * rng.uniform(0.9, 1.15)
    cx, cy = width / 2.0, height / 2.0
    r_max = min_dim * 0.45
    # start in the outer channel, clear of the 0.82·R_max outer arc
    x = cx - r_max * 0.76
    y = cy - r_max * 0.42
    # down-right, hugged by the arena rim and the outermost bowl arc
    angle = math.radians(float(rng.uniform(62.0, 76.0)))
    speed = r_max * float(rng.uniform(0.95, 1.10))
    return {
        "x": float(x),
        "y": float(y),
        "vx": math.cos(angle) * speed,
        "vy": math.sin(angle) * speed,
        "r": float(radius),
        "color": NEON[int(rng.integers(0, len(NEON)))],
        "last_split": -10.0,
        "phase": 0.0,
        "age": 0.0,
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


def _simulate_multiplier(width, height, frames, fps, rng, snapshot_glass=True):
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    r_max = min_dim * 0.45
    arcs, multipliers, glass = _make_multiplier_world(rng, width, height)
    balls = [_multiplier_ball(rng, width, height, min_dim)]
    glass_particles = []
    glass_fade = 1.0
    reset_timer = None
    collapse_timer = None
    gravity = min_dim * 0.75
    split_budget = {"x3": 3, "x4": 3, "x5": 3, "x6": 3}
    dt = 1.0 / max(1, fps)
    substeps = 2

    for frame_index in range(frames):
        seconds = frame_index * dt
        for arc in arcs:
            arc["start"] = (arc["start"] + arc["speed"] * dt) % 360.0

        for chip in multipliers:               # bonus chips appear only through holes
            if chip.get("hidden") and not chip.get("revealed"):
                chip["revealed"] = not _chip_is_covered(chip, glass)

        for fragment in glass:                 # detached shards fall and fade out
            if fragment["state"] != "falling":
                continue
            fragment["vy"] += gravity * 0.55 * dt
            fragment["x"] += fragment["vx"] * dt
            fragment["y"] += fragment["vy"] * dt
            fragment["angle"] += fragment["spin"] * dt
            fragment["fade"] = max(0.12, fragment["fade"] - dt * 0.20)
            if fragment["y"] - fragment["hit_r"] > height:
                fragment["state"] = "gone"

        if not balls:                          # the hero ball can always re-enter
            balls.append(_multiplier_ball(rng, width, height, min_dim))
        for ball in balls:                     # recycle settled balls from the left edge
            ball["age"] = float(ball.get("age", 0.0)) + dt
            if ball["age"] > 8.0:
                ball.update(_multiplier_ball(rng, width, height, min_dim))
                ball["last_split"] = seconds - 2.0

        new_balls = []
        step = dt / substeps
        for _ in range(substeps):
            for ball in list(balls):
                ball["vy"] += gravity * step
                ball["phase"] = max(0.0, ball.get("phase", 0.0) - step)
                ball["x"] += ball["vx"] * step
                ball["y"] += ball["vy"] * step
                dx, dy = ball["x"] - cx, ball["y"] - cy
                distance = math.hypot(dx, dy)
                # multiplier-born balls briefly fly over the bowl before falling in
                if distance > 0.0 and ball["phase"] <= 0.0:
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
                            ball["vx"] -= (1.0 + MULTIPLIER_BOUNCE) * radial * nx
                            ball["vy"] -= (1.0 + MULTIPLIER_BOUNCE) * radial * ny
                            # slight random kick along the arc keeps the bowl alive
                            spin = math.radians(float(rng.uniform(-5.0, 5.0)))
                            cos_a, sin_a = math.cos(spin), math.sin(spin)
                            ball["vx"], ball["vy"] = (
                                ball["vx"] * cos_a - ball["vy"] * sin_a,
                                ball["vx"] * sin_a + ball["vy"] * cos_a)
                        break
                _reflect_inside_arena(ball, cx, cy, r_max)
            # chips split balls only after every ball was moved and clamped
            for ball in list(balls):
                for chip in multipliers:
                    if chip.get("hidden") and not chip.get("revealed"):
                        continue
                    if chip.get("charges", 0) <= 0:
                        continue
                    reach = chip["radius"] + ball["r"] + chip.get("hit_pad", 0.0)
                    if math.hypot(ball["x"] - chip["x"], ball["y"] - chip["y"]) > reach:
                        continue
                    if seconds - ball["last_split"] < 0.6:
                        continue
                    budget = max(0, MAX_MULTIPLIER_BALLS - len(balls) - len(new_balls))
                    extra = min(split_budget.get(chip["label"], 1), budget)
                    speed = max(min_dim * 0.52,
                                math.hypot(ball["vx"], ball["vy"]) * 1.15)
                    direction = math.atan2(ball["vy"], ball["vx"])
                    push = chip.get("push")
                    if push is not None:           # chips fling the wave up over the bowl
                        direction = math.radians(push)
                    base = max(2.0, ball["r"] * 0.85)
                    for index in range(extra):
                        if push is not None and index % 2 == 1:
                            # half the burst is fired up-right straight at the glass
                            child_dir = math.radians(float(rng.uniform(-70.0, -35.0)))
                        else:
                            spread = math.radians(
                                34.0 * (index + 1) * (1 if index % 2 == 0 else -1))
                            child_dir = direction + spread
                        child = {
                            "x": ball["x"], "y": ball["y"],
                            "vx": math.cos(child_dir) * speed,
                            "vy": math.sin(child_dir) * speed,
                            "r": base,
                            "color": NEON[int(rng.integers(0, len(NEON)))],
                            "last_split": seconds,
                            "phase": 0.80,
                            "age": 0.0,
                        }
                        _reflect_inside_arena(child, cx, cy, r_max)
                        new_balls.append(child)
                    ball["last_split"] = seconds
                    chip["charges"] = chip.get("charges", 1) - 1
                    if push is not None:
                        launch = max(speed * 0.85, min_dim * 0.55)
                        ball["vx"] = math.cos(direction) * launch
                        ball["vy"] = math.sin(direction) * launch
                        ball["phase"] = 0.60
                    else:
                        ball["vx"] -= ball["vx"] * 0.5
                        ball["vy"] = -abs(ball["vy"]) * 0.35 - min_dim * 0.05
            # shatter glass: a first hit cracks a shard, a second detaches it
            for fragment in glass:
                if fragment["state"] not in ("intact", "cracked"):
                    continue
                if seconds - fragment["last_hit"] < 0.35:
                    continue
                origin_x, origin_y = fragment["origin"]
                for ball in balls:
                    dx = ball["x"] - origin_x
                    dy = ball["y"] - origin_y
                    reach = fragment["hit_r"] + ball["r"]
                    if dx * dx + dy * dy > reach * reach:
                        continue
                    if not _point_in_polygon(ball["x"], ball["y"], fragment["points"]):
                        continue
                    if _hit_glass_fragment(fragment, ball, rng, min_dim, seconds):
                        distance = max(1e-6, math.hypot(dx, dy))
                        nx, ny = dx / distance, dy / distance
                        along = ball["vx"] * nx + ball["vy"] * ny
                        if along < 0.0:
                            ball["vx"] -= 1.35 * along * nx
                            ball["vy"] -= 1.35 * along * ny
                        ball["vx"] *= 0.96
                        ball["vy"] *= 0.96
                        glass_particles.extend(_burst(ball, rng, fragment["fill"])[:6])
                    break
            # safety net for non-finite coordinates only: the boundary keeps the rest in
            for ball in balls:
                if not (math.isfinite(ball["x"]) and math.isfinite(ball["y"])):
                    ball.update(_multiplier_ball(rng, width, height, min_dim))
                    ball["last_split"] = seconds - 2.0
                else:
                    _reflect_inside_arena(ball, cx, cy, r_max)
        balls.extend(new_balls)
        glass_particles = _decay_particles(glass_particles, gravity, dt)

        broken_ratio = _glass_broken_ratio(glass)
        # once most of the pane is gone the remaining shards lose their grip
        if collapse_timer is None and 0.55 < broken_ratio <= 0.8:
            collapse_timer = 0.0
        if collapse_timer is not None and broken_ratio <= 0.8:
            collapse_timer -= dt
            if collapse_timer <= 0.0:
                for fragment in glass:
                    if fragment["state"] == "intact":
                        demo = {"vx": float(rng.uniform(-0.12, 0.12)) * min_dim,
                                "vy": min_dim * 0.22}
                        _hit_glass_fragment(fragment, demo, rng, min_dim, seconds)
                        _hit_glass_fragment(fragment, demo, rng, min_dim, seconds)
                        glass_particles.extend(_burst(
                            {"x": fragment["origin"][0], "y": fragment["origin"][1]},
                            rng, fragment["fill"])[:4])
                        break
                collapse_timer = 0.12
        if broken_ratio > 0.8:
            collapse_timer = None
        if reset_timer is None and broken_ratio > 0.8:
            reset_timer = 2.0
        if reset_timer is not None:
            reset_timer -= dt
            if reset_timer <= 0.0:             # a fresh sheet fades in after the pause
                glass = _make_glass(rng, width, height)
                glass_particles.clear()
                glass_fade = 0.0
                reset_timer = None
                collapse_timer = None
                for chip in multipliers:       # hidden chips hide again behind new glass
                    if chip.get("hidden"):
                        chip["revealed"] = False
                        chip["charges"] = chip.get("max_charges", chip.get("charges", 6))
        if glass_fade < 1.0:
            glass_fade = min(1.0, glass_fade + dt / 0.9)

        yield {"kind": "multiplier", "arcs": [dict(arc) for arc in arcs],
               "multipliers": [dict(chip) for chip in multipliers],
               "balls": [dict(ball) for ball in balls],
               "glass": _copy_glass(glass) if snapshot_glass else glass,
               "glass_fade": glass_fade,
               "glass_particles": list(glass_particles),
               "ball_r": max(2.5, min_dim * 0.015)}


def _rotated(local, angle_deg, origin_x, origin_y):
    angle = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return [(origin_x + px * cos_a - py * sin_a,
             origin_y + px * sin_a + py * cos_a) for px, py in local]


def _glass_original(fragment):
    origin_x, origin_y = fragment["origin"]
    return [(origin_x + px, origin_y + py) for px, py in fragment["local"]]


def _glass_outline(fragment):
    if fragment["state"] == "falling":
        return _rotated(fragment["local"], fragment["angle"],
                        fragment["x"], fragment["y"])
    return _glass_original(fragment)


def _glass_crack_lines(fragment):
    if fragment["state"] == "falling":
        return [_rotated(line, fragment["angle"], fragment["x"], fragment["y"])
                for line in fragment["cracks"]]
    origin_x, origin_y = fragment["origin"]
    return [[(origin_x + px, origin_y + py) for px, py in line]
            for line in fragment["cracks"]]


def _glass_edge_alpha(fragment):
    """White outlines are visible only on detached shards (never on the intact sheet)."""
    if fragment["state"] == "falling":
        return int(round(215.0 * fragment["fade"]))
    return 0


def _draw_glass(frame, glass, fade, width, height):
    """Smooth gradient sheet above the scene; the shard grid stays hidden until it breaks."""
    cx, cy = width / 2.0, height / 2.0
    r_max = min(width, height) * 0.45
    x0 = max(0, int(cx) - 2)
    x1 = min(width, int(cx + r_max) + 16)
    y0 = max(0, int(cy - r_max) - 16)
    y1 = height                               # falling shards can reach the bottom edge
    if x1 <= x0 or y1 <= y0:
        return frame
    overlay = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    inside = (np.hypot(xx - cx, yy - cy) <= r_max) & (xx >= cx)
    for row in range(overlay.shape[0]):
        overlay[row, :, :3] = _glass_color_at(y0 + row, cy, r_max)
    overlay[..., 3] = (inside.astype(np.float32) *
                       (0.35 * max(0.0, min(1.0, fade))) * 255.0).astype(np.uint8)
    image = Image.fromarray(overlay)
    draw = ImageDraw.Draw(image)

    def offset(points):
        return [(int(round(px)) - x0, int(round(py)) - y0) for px, py in points]

    # Punch holes where the shards have already detached; the scene shows through.
    for fragment in glass:
        if fragment["state"] in ("falling", "gone"):
            draw.polygon(offset(_glass_original(fragment)), fill=(0, 0, 0, 0))

    for fragment in glass:                    # detached shards keep falling on top
        if fragment["state"] != "falling":
            continue
        alpha_byte = max(0, min(255, int(round(min(0.55, fragment["alpha"] * 1.6) *
                                               fragment["fade"] * 255.0))))
        outline = offset(_glass_outline(fragment))
        draw.polygon(outline, fill=tuple(fragment["fill"]) + (alpha_byte,))
        draw.line(outline + [outline[0]],
                  fill=(238, 243, 255, _glass_edge_alpha(fragment)), width=1)
        for line in _glass_crack_lines(fragment):
            if len(line) > 1:
                draw.line(offset(line),
                          fill=(248, 251, 255, _glass_edge_alpha(fragment)), width=1)

    # Cracks are the only white geometry on a still-attached shard.
    for fragment in glass:
        if fragment["state"] != "cracked":
            continue
        alpha_byte = max(0, min(255, int(round(225.0 * fade))))
        for line in _glass_crack_lines(fragment):
            if len(line) > 1:
                draw.line(offset(line), fill=(248, 251, 255, alpha_byte), width=1)

    # A thin bright seam marks the straight edge of the glass at the arena centre.
    if fade > 0.05:
        seam = int(round(150.0 * fade))
        draw.line([(int(round(cx)) - x0, int(round(cy - r_max)) - y0),
                   (int(round(cx)) - x0, int(round(cy + r_max)) - y0)],
                  fill=(235, 244, 255, seam), width=1)

    layer = np.array(image)
    alpha = layer[..., 3:4].astype(np.float32) / 255.0
    base = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(
        base * (1.0 - alpha) + layer[..., :3].astype(np.float32) * alpha,
        0, 255).astype(np.uint8)
    return frame


def _arena_segments(segments=128):
    """Right side violet/pink, fading to cyan on the left (TikTok arena rim)."""
    step = 360.0 / segments
    for index in range(segments):
        position = index / float(max(1, segments - 1))
        yield index * step, index * step + step + 0.8, \
            _gradient(((255, 64, 220), (150, 120, 255), (0, 229, 255)), position)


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


def _visible_multipliers(state):
    """Hidden chips stay invisible until the covering shard has fallen away."""
    return [chip for chip in state.get("multipliers", ())
            if not (chip.get("hidden") and not chip.get("revealed"))]


def _draw_multiplier_cv2(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    arena = _max_radius(width, height)
    thickness = max(1, int(min(width, height) * 0.008))
    center = (int(round(cx)), int(round(cy)))
    _draw_arena_cv2(frame, cx, cy, arena, thickness)
    for arc in state["arcs"]:
        radius = max(2, int(round(arc["radius"])))
        cv2.ellipse(frame, center, (radius, radius), 0, arc["start"],
                    arc["start"] + arc["span"], _shade(arc["color"], 0.28),
                    thickness * 3, cv2.LINE_AA)
        cv2.ellipse(frame, center, (radius, radius), 0, arc["start"],
                    arc["start"] + arc["span"], _shade(arc["color"], 1.0),
                    thickness, cv2.LINE_AA)
        for edge in (arc["start"], arc["start"] + arc["span"]):
            angle = math.radians(edge)
            spot = (int(round(cx + math.cos(angle) * radius)),
                    int(round(cy + math.sin(angle) * radius)))
            cv2.circle(frame, spot, max(1, int(round(thickness * 1.5))),
                       _shade(arc["color"], 1.15), -1, cv2.LINE_AA)
    for ball in state["balls"]:
        _draw_glossy_ball_cv2(frame, ball)
    # glass is the nearest layer over the arcs and balls
    frame = _draw_glass(frame, state.get("glass", []),
                        state.get("glass_fade", 1.0), width, height)
    chips = _visible_multipliers(state)
    for chip in chips:
        spot = (int(round(chip["x"])), int(round(chip["y"])))
        radius = max(2, int(round(chip["radius"])))
        cv2.circle(frame, spot, radius, _shade(chip["color"], 0.22), -1, cv2.LINE_AA)
        cv2.circle(frame, spot, radius, _shade(chip["color"], 1.0), 2, cv2.LINE_AA)
    for chip in chips:
        _draw_text(frame, chip["label"], (chip["x"], chip["y"]),
                   int(chip["radius"] * 1.25), (255, 255, 255), 0.95)
    for spark in state.get("glass_particles", ()):
        fade = max(0.0, spark["life"] / spark["total"])
        cv2.circle(frame, (int(round(spark["x"])), int(round(spark["y"]))),
                   max(1, int(round(2.0 + 2.5 * fade))),
                   _shade(spark["color"], 0.45 + 0.55 * fade), -1, cv2.LINE_AA)
    return frame


def _draw_multiplier_pil(width, height, cx, cy, state):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = BG
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    thickness = max(1, int(min(width, height) * 0.008))
    arena = _max_radius(width, height)
    _draw_arena_pil(draw, cx, cy, arena, thickness)
    for arc in state["arcs"]:
        radius = max(2, int(round(arc["radius"])))
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        draw.arc(box, arc["start"], arc["start"] + arc["span"],
                 fill=_shade(arc["color"], 0.28), width=thickness * 3)
        draw.arc(box, arc["start"], arc["start"] + arc["span"],
                 fill=_shade(arc["color"], 1.0), width=thickness)
        cap = max(1.0, thickness * 1.5)
        for edge in (arc["start"], arc["start"] + arc["span"]):
            angle = math.radians(edge)
            ex, ey = cx + math.cos(angle) * radius, cy + math.sin(angle) * radius
            draw.ellipse((ex - cap, ey - cap, ex + cap, ey + cap),
                         fill=_shade(arc["color"], 1.15))
    for ball in state["balls"]:
        _draw_glossy_ball_pil(draw, ball)
    frame = np.array(image)
    frame = _draw_glass(frame, state.get("glass", []),
                        state.get("glass_fade", 1.0), width, height)
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    chips = _visible_multipliers(state)
    for chip in chips:
        radius = max(2.0, chip["radius"])
        draw.ellipse((chip["x"] - radius, chip["y"] - radius,
                      chip["x"] + radius, chip["y"] + radius),
                     fill=_shade(chip["color"], 0.22),
                     outline=_shade(chip["color"], 1.0), width=2)
    frame = np.array(image)
    for chip in chips:
        frame = _draw_text(frame, chip["label"], (chip["x"], chip["y"]),
                           int(chip["radius"] * 1.25), (255, 255, 255), 0.95)
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    for spark in state.get("glass_particles", ()):
        fade = max(0.0, spark["life"] / spark["total"])
        radius = 2.0 + 2.5 * fade
        draw.ellipse((spark["x"] - radius, spark["y"] - radius,
                      spark["x"] + radius, spark["y"] + radius),
                     fill=_shade(spark["color"], 0.45 + 0.55 * fade))
    return np.array(image)


def _draw_multiplier_scene(width, height, cx, cy, state):
    drawer = _draw_multiplier_cv2 if cv2 is not None else _draw_multiplier_pil
    return drawer(width, height, cx, cy, state)


# --- simulation (rings / tunnel) -------------------------------------------

def _tunnel_base_speed(min_dim):
    return min_dim * 0.45 * 1.1


def _launch_tunnel_ball(ball, rng, cx, cy, rings, min_dim):
    """Spawn in the centre and leave through the inner slit at a calm speed."""
    if not rings:
        _reset_ball(ball, rng, cx, cy, min_dim)
        return
    angle = math.radians(rings[0]["gap_center"] +
                         float(rng.uniform(-6.0, 6.0)))
    speed = _tunnel_base_speed(min_dim)
    ball["x"], ball["y"] = cx, cy
    ball["vx"] = math.cos(angle) * speed
    ball["vy"] = math.sin(angle) * speed


def _simulate_loop(width, height, frames, fps, rng, make_rings, kind):
    """Yield state dicts for the classic rings and the tunnel styles."""
    cx, cy = width / 2.0, height / 2.0
    min_dim = float(min(width, height))
    ball_r = max(3.0, min_dim * 0.018)
    tunnel = kind == "tunnel"
    gravity = min_dim * 0.9
    debris_gravity = min_dim * 0.9
    base_speed = _tunnel_base_speed(min_dim) if tunnel else 0.0
    rings = make_rings(rng, min_dim)
    spin_dir = (1.0 if rings and rings[0]["speed"] >= 0.0 else -1.0)
    ball = {"x": cx, "y": cy, "vx": 0.0, "vy": 0.0}
    _reset_ball(ball, rng, cx, cy, min_dim)
    if tunnel:                   # the tunnel starts from its very centre
        _launch_tunnel_ball(ball, rng, cx, cy, rings, min_dim)
    trail = []
    particles = []
    dt = 1.0 / max(1, fps)
    substeps = 3 if tunnel else 2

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
                if tunnel:
                    spin_dir *= -1.0
                    if rings:
                        _reverse_ring_spin(rings, seconds)
                    # a fresh 1.1 R_max baseline, with an exit kick of up to ±25°
                    direction = math.atan2(ball["vy"], ball["vx"]) + \
                        math.radians(float(rng.uniform(-25.0, 25.0)))
                    ball["vx"] = math.cos(direction) * base_speed
                    ball["vy"] = math.sin(direction) * base_speed
                if not rings:
                    rings = make_rings(rng, min_dim)
                    # a new batch starts from the centre, not from the escape point
                    if tunnel:
                        spin_dir = 1.0 if rings[0]["speed"] >= 0.0 else -1.0
                        _launch_tunnel_ball(ball, rng, cx, cy, rings, min_dim)
                    else:
                        _reset_ball(ball, rng, cx, cy, min_dim)
                        ball["x"], ball["y"] = cx, cy
            else:
                nx, ny = dx / distance, dy / distance
                ball["x"] = cx + nx * limit
                ball["y"] = cy + ny * limit
                normal_speed = ball["vx"] * nx + ball["vy"] * ny
                if normal_speed > 0.0:
                    # honest elastic reflection: no sticking, damping or speed tie
                    ball["vx"] -= 2.0 * normal_speed * nx
                    ball["vy"] -= 2.0 * normal_speed * ny
                if not tunnel:
                    ball["vx"] *= 0.995
                    ball["vy"] *= 0.995
        trail.append((ball["x"], ball["y"]))
        del trail[:-(22 if tunnel else 12)]
        particles = _decay_particles(particles, debris_gravity, dt)
        yield {"kind": kind, "rings": list(rings), "ball": dict(ball),
               "trail": list(trail), "particles": list(particles),
               "ball_r": ball_r, "spin_dir": spin_dir}


def _simulate(width, height, frames, fps, rng):
    return _simulate_loop(width, height, frames, fps, rng, _make_rings, "rings")


_GPU_RENDERERS = {}
_GPU_CONSECUTIVE_ERRORS = 0
_GPU_ERROR_LIMIT = 3


def _gpu_record_error():
    global _GPU_CONSECUTIVE_ERRORS
    _GPU_CONSECUTIVE_ERRORS += 1


def _gpu_record_success():
    global _GPU_CONSECUTIVE_ERRORS
    _GPU_CONSECUTIVE_ERRORS = 0


def reset_gpu_errors():
    """Clear the consecutive-failure counter so a new run can retry the GPU."""
    global _GPU_CONSECUTIVE_ERRORS
    _GPU_CONSECUTIVE_ERRORS = 0


def _gpu_renderer(width, height, create=True):
    """One standalone GL context per (thread, size); None -> CPU fallback."""
    if _GPU_CONSECUTIVE_ERRORS >= _GPU_ERROR_LIMIT:
        return None
    try:
        from moments import retention_gpu
        if not retention_gpu.available():
            return None
    except Exception:
        _gpu_record_error()
        return None
    key = (threading.get_ident(), int(width), int(height))
    renderer = _GPU_RENDERERS.get(key)
    if renderer is not None:
        return renderer
    if not create:
        return None
    try:
        renderer = retention_gpu.RetentionGL(width, height)
    except Exception:
        _gpu_record_error()
        return None
    if len(_GPU_RENDERERS) >= 4:
        for stale in _GPU_RENDERERS.values():
            try:
                stale.release()
            except Exception:
                pass
        _GPU_RENDERERS.clear()
    _GPU_RENDERERS[key] = renderer
    return renderer


def _drop_gpu_renderer(width, height):
    key = (threading.get_ident(), int(width), int(height))
    renderer = _GPU_RENDERERS.pop(key, None)
    if renderer is not None:
        try:
            renderer.release()
        except Exception:
            pass


def _render_frame_cpu(state, width, height):
    cx, cy = width / 2.0, height / 2.0
    if state["kind"] in ("rings", "tunnel"):
        tunnel = state["kind"] == "tunnel"
        return _draw_rings_scene(
            width, height, cx, cy, state["rings"], state["ball"],
            state["trail"], state["particles"], state["ball_r"],
            0.45 if tunnel else 1.0,
            ball_color=(70, 170, 255) if tunnel else BALL_COLOR,
            teardrop=tunnel)
    if state["kind"] == "countdown":
        return _draw_countdown_scene(width, height, cx, cy, state)
    return _draw_multiplier_scene(width, height, cx, cy, state)


def _render_frame(state, width, height, allow_gpu_create=True):
    renderer = _gpu_renderer(width, height, create=allow_gpu_create)
    if renderer is not None:
        try:
            frame = renderer.render(state)
        except Exception:
            _gpu_record_error()
            _drop_gpu_renderer(width, height)
        else:
            _gpu_record_success()
            return frame
    return _render_frame_cpu(state, width, height)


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
        count = COUNTDOWN_START
        ball_r = max(3.0, min_dim * 0.024)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        distance = ring["inner"] * rng.uniform(0.25, 0.65)
        ball = {"x": cx + math.cos(angle) * distance,
                "y": cy + math.sin(angle) * distance, "vx": 0.0, "vy": 0.0}
        trail = [(cx + math.cos(angle - 0.05 * step) * distance * (1.0 - 0.02 * step),
                  cy + math.sin(angle - 0.05 * step) * distance * (1.0 - 0.02 * step))
                 for step in range(1, 12)]
        mask = _countdown_mask(width, height, ring)
        return {"kind": "countdown", "ring": ring, "ball": ball, "trail": trail,
                "particles": [], "flashes": [], "ball_r": ball_r, "count": count,
                "mask": mask, "mask_revision": 1, "round_id": 1,
                "cache_token": float(rng.random()),
                "erased": [], "erased_new": [],
                "ball_color": (185, 245, 255)}
    if style == "multiplier":
        arcs, multipliers, glass = _make_multiplier_world(rng, width, height)
        for arc in arcs:
            arc["start"] = (arc["start"] + arc["speed"] * float(phase)) % 360.0
        for chip in multipliers:
            chip["angle"] = (chip["angle"] + chip["speed"] * float(phase)) % 360.0
            _place_multiplier(chip, cx, cy)
        # the reference starts with exactly one hero ball at the left rim
        balls = [_multiplier_ball(rng, width, height, min_dim)]
        balls[0]["x"] = cx - min_dim * 0.45 * 0.62
        balls[0]["y"] = cy + min_dim * 0.45 * 0.42
        # show the mechanic in the preview: some shards cracked, one already falling
        demo_ball = {"vx": 0.0, "vy": min_dim * 0.2}
        for index, fragment in enumerate(glass[:3]):
            _hit_glass_fragment(fragment, demo_ball, rng, min_dim, -5.0)
            if index == 1:
                _hit_glass_fragment(fragment, demo_ball, rng, min_dim, -5.0)
                fragment["y"] += min_dim * 0.04
        return {"kind": "multiplier", "arcs": arcs, "multipliers": multipliers,
                "balls": balls, "ball_r": max(2.0, min_dim * 0.012),
                "glass": glass, "glass_fade": 1.0, "glass_particles": []}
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
    return _render_frame(_still_state(key, width, height, phase, seed), width, height,
                          allow_gpu_create=False)


def render_rings_retention(output_path: str, width: int, height: int, duration: float,
                           fps: int = RETENTION_FPS, seed: int = None,
                           ffmpeg_bin: str = None, style: str = "rings",
                           stop_event=None, progress_cb=None,
                           timeout_seconds=None) -> str:
    """Render the retention animation into a silent H.264 MP4 and return its path.

    ``proc.stderr`` is drained in a background thread so FFmpeg can never block on a
    full pipe.  ``stop_event`` cancels the render, ``timeout_seconds`` bounds slow
    runs (default: 6x the clip duration, at least 60 s) and
    ``progress_cb(frame_index, total_frames)`` reports frame progress.
    """
    width, height = _even(width), _even(height)
    key = retention_style_key(style)
    fps = max(1, int(fps))
    duration_value = max(0.0, float(duration))
    frames = max(1, int(round(duration_value * fps)))
    if timeout_seconds is None:
        timeout_seconds = max(60.0, duration_value * 6.0)
    else:
        timeout_seconds = float(timeout_seconds)

    def remove_partial():
        try:
            if output_path and os.path.isfile(output_path):
                os.remove(output_path)
        except OSError:
            pass

    if stop_event is not None and stop_event.is_set():
        remove_partial()
        raise RetentionCancelled("🛑 Бурмалда остановлена пользователем.")

    rng = np.random.default_rng(seed)
    if key == "tunnel":
        simulation = _simulate_loop(width, height, frames, fps, rng, _make_tunnel, "tunnel")
    elif key == "countdown":
        simulation = _simulate_countdown(width, height, frames, fps, rng)
    elif key == "multiplier":
        simulation = _simulate_multiplier(width, height, frames, fps, rng,
                                          snapshot_glass=False)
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
    started = time.monotonic()
    process = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    stderr_tail = bytearray()
    stderr_lock = threading.Lock()
    stderr_limit = 8192

    def drain_stderr():
        try:
            while True:
                chunk = process.stderr.readline(4096)
                if not chunk:
                    break
                with stderr_lock:
                    stderr_tail.extend(chunk)
                    overflow = len(stderr_tail) - stderr_limit
                    if overflow > 0:
                        del stderr_tail[:overflow]
        except Exception:
            pass
        finally:
            try:
                process.stderr.close()
            except Exception:
                pass

    def stderr_text():
        with stderr_lock:
            return bytes(stderr_tail).decode("utf-8", "replace").strip()

    def close_stdin():
        try:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
        except Exception:
            pass

    def terminate_process():
        if process.poll() is not None:
            return
        try:
            process.terminate()
        except Exception:
            pass
        try:
            process.wait(timeout=2.0)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass
            try:
                process.wait(timeout=2.0)
            except Exception:
                pass

    drainer = threading.Thread(target=drain_stderr, daemon=True)
    drainer.start()
    render_failed = False
    try:
        for frame_index, state in enumerate(simulation):
            if stop_event is not None and stop_event.is_set():
                raise RetentionCancelled("🛑 Бурмалда остановлена пользователем.")
            if time.monotonic() - started > timeout_seconds:
                raise RuntimeError("FFmpeg не смог закодировать залипалку: "
                                   "превышено допустимое время генерации.")
            if process.poll() is not None:
                drainer.join(timeout=2.0)
                raise RuntimeError("FFmpeg не смог закодировать залипалку: " +
                                   (stderr_text()[:400] or "процесс завершился раньше времени"))
            frame = _render_frame(state, width, height)
            try:
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
            except (BrokenPipeError, OSError):
                drainer.join(timeout=2.0)
                raise RuntimeError("FFmpeg не смог закодировать залипалку: " +
                                   (stderr_text()[:400] or "канал ввода закрыт"))
            if progress_cb is not None and (
                    frame_index == 0 or (frame_index + 1) % 24 == 0
                    or frame_index + 1 == frames):
                try:
                    progress_cb(frame_index, frames)
                except Exception:
                    pass
        close_stdin()
        while process.poll() is None:
            if stop_event is not None and stop_event.is_set():
                raise RetentionCancelled("🛑 Бурмалда остановлена пользователем.")
            if time.monotonic() - started > timeout_seconds:
                raise RuntimeError("FFmpeg не смог закодировать залипалку: "
                                   "превышено допустимое время генерации.")
            time.sleep(0.02)
        drainer.join(timeout=5.0)
        if process.returncode != 0:
            raise RuntimeError("FFmpeg не смог закодировать залипалку: %s"
                               % stderr_text()[:400])
    except BaseException:
        render_failed = True
        raise
    finally:
        close_stdin()
        if process.poll() is None:
            terminate_process()
        try:
            drainer.join(timeout=5.0)
        except Exception:
            pass
        try:
            process.stderr.close()
        except Exception:
            pass
        # Windows keeps the output file locked until FFmpeg exits, so the partial
        # file can only be removed after terminate_process() has waited for it.
        if render_failed:
            remove_partial()
    return output_path
