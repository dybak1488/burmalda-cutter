"""GPU renderer for the retention animations.

The simulation still runs on the CPU (it is tiny and deterministic); this module
only rasterises the scene with OpenGL 3.3 through ``moderngl``.  Smooth SDF
arcs/circles and a two-pass HDR bloom give the same look as the TikTok
references.  ``retention.py`` transparently falls back to Pillow/OpenCV when
no GPU context can be created.
"""

from __future__ import annotations

import math
import os

import numpy as np

try:                                   # pragma: no cover - exercised on GPU machines
    import moderngl
except Exception:                      # pragma: no cover
    moderngl = None

TAU = 2.0 * math.pi


def available() -> bool:
    if moderngl is None:
        return False
    if os.environ.get("BURMALDA_RETENTION_GPU", "").strip() in ("0", "false", "off"):
        return False
    return True


# --- shaders ----------------------------------------------------------------

_QUAD_VS = """
#version 330 core
in vec2 in_pos;
uniform vec2 u_center;
uniform vec2 u_half;
uniform vec2 u_viewport;
out vec2 v_local;
void main() {
    v_local = in_pos * u_half;
    vec2 p = u_center + v_local;
    vec2 ndc = vec2(p.x / u_viewport.x * 2.0 - 1.0,
                    1.0 - p.y / u_viewport.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
}
"""

_CIRCLE_FS = """
#version 330 core
uniform vec3 u_color;
uniform float u_radius;
uniform float u_alpha;
uniform float u_halo;
in vec2 v_local;
out vec4 f_color;
void main() {
    float d = length(v_local) - u_radius;
    float aa = max(0.75, fwidth(d));
    float core = 1.0 - smoothstep(-aa, aa, d);
    float glow = exp(-max(d, 0.0) / max(1.0, u_radius * 0.42)) * u_halo;
    f_color = vec4(u_color * (core + glow) * u_alpha, core * u_alpha);
}
"""

_ARC_FS = """
#version 330 core
uniform vec3 u_color;
uniform vec3 u_color2;
uniform float u_radius;
uniform float u_thickness;
uniform float u_start;
uniform float u_span;
uniform float u_alpha;
uniform float u_halo;
uniform float u_gradient;
in vec2 v_local;
out vec4 f_color;
const float TAU = 6.28318530718;
void main() {
    float r = length(v_local);
    float ang = atan(v_local.y, v_local.x);
    float d;
    if (u_span >= TAU - 0.001) {
        d = abs(r - u_radius) - u_thickness;
    } else {
        float rel = mod(ang - u_start, TAU);
        if (rel <= u_span) {
            d = abs(r - u_radius) - u_thickness;
        } else {
            vec2 p0 = u_radius * vec2(cos(u_start), sin(u_start));
            vec2 p1 = u_radius * vec2(cos(u_start + u_span), sin(u_start + u_span));
            d = min(length(v_local - p0), length(v_local - p1)) - u_thickness;
        }
    }
    float aa = max(0.75, fwidth(d));
    float core = 1.0 - smoothstep(-aa, aa, d);
    float glow = exp(-max(d, 0.0) / max(1.0, u_thickness * 2.5)) * u_halo;
    vec3 col = u_color;
    if (u_gradient > 0.5) {
        float t = 0.5 + 0.5 * cos(ang);
        col = mix(u_color, u_color2, t);
    }
    f_color = vec4(col * (core + glow) * u_alpha, core * u_alpha);
}
"""

_TEX_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_half;
uniform float u_alpha;
uniform float u_boost;
in vec2 v_local;
out vec4 f_color;
void main() {
    vec2 uv = v_local / (2.0 * u_half) + 0.5;
    vec4 c = texture(u_tex, uv);
    f_color = vec4(c.rgb * u_boost, c.a * u_alpha);
}
"""

_POLY_VS = """
#version 330 core
in vec2 in_pos;
in float in_alpha;
uniform vec2 u_viewport;
out float v_alpha;
out float v_y;
void main() {
    v_alpha = in_alpha;
    v_y = in_pos.y;
    vec2 ndc = vec2(in_pos.x / u_viewport.x * 2.0 - 1.0,
                    1.0 - in_pos.y / u_viewport.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
}
"""

_POLY_FS = """
#version 330 core
uniform vec3 u_top;
uniform vec3 u_bottom;
uniform vec2 u_range;
uniform float u_alpha;
in float v_alpha;
in float v_y;
out vec4 f_color;
void main() {
    float t = clamp((v_y - u_range.x) / max(1.0, u_range.y - u_range.x), 0.0, 1.0);
    f_color = vec4(mix(u_top, u_bottom, t), v_alpha * u_alpha);
}
"""

_SOLID_VS = """
#version 330 core
in vec2 in_pos;
uniform vec2 u_viewport;
void main() {
    vec2 ndc = vec2(in_pos.x / u_viewport.x * 2.0 - 1.0,
                    1.0 - in_pos.y / u_viewport.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
}
"""

_SOLID_FS = """
#version 330 core
uniform vec3 u_color;
uniform float u_alpha;
out vec4 f_color;
void main() {
    f_color = vec4(u_color, u_alpha);
}
"""

_FULL_VS = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_BRIGHT_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform float u_threshold;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    float l = max(max(c.r, c.g), c.b);
    vec3 bright = c * smoothstep(u_threshold, u_threshold + 0.8, l);
    f_color = vec4(bright, 1.0);
}
"""

_BLUR_FS = """
#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_dir;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb * 0.227027;
    c += (texture(u_tex, v_uv + u_dir * 1.384615).rgb +
          texture(u_tex, v_uv - u_dir * 1.384615).rgb) * 0.316216;
    c += (texture(u_tex, v_uv + u_dir * 3.230769).rgb +
          texture(u_tex, v_uv - u_dir * 3.230769).rgb) * 0.070270;
    f_color = vec4(c, 1.0);
}
"""

_COMPOSITE_FS = """
#version 330 core
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_intensity;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 scene = texture(u_scene, v_uv).rgb;
    vec3 bloom = texture(u_bloom, v_uv).rgb;
    vec3 col = scene + bloom * u_intensity;
    col = clamp(col, 0.0, 1.0);
    f_color = vec4(col, 1.0);
}
"""


def _norm(color):
    return (float(color[0]) / 255.0, float(color[1]) / 255.0,
            float(color[2]) / 255.0)


class RetentionGL:
    """Reusable standalone OpenGL context and all rendering programs."""

    def __init__(self, width, height):
        if moderngl is None:
            raise RuntimeError("moderngl is not installed")
        self.width = int(width)
        self.height = int(height)
        self.ctx = moderngl.create_standalone_context(require=330)
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)
        try:
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        except Exception:
            pass

        self.quad = ctx.buffer(np.array(
            [-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.circle_prog = ctx.program(vertex_shader=_QUAD_VS,
                                       fragment_shader=_CIRCLE_FS)
        self.arc_prog = ctx.program(vertex_shader=_QUAD_VS,
                                    fragment_shader=_ARC_FS)
        self.tex_prog = ctx.program(vertex_shader=_QUAD_VS,
                                    fragment_shader=_TEX_FS)
        self.poly_prog = ctx.program(vertex_shader=_POLY_VS,
                                     fragment_shader=_POLY_FS)
        self.solid_prog = ctx.program(vertex_shader=_SOLID_VS,
                                      fragment_shader=_SOLID_FS)
        self.bright_prog = ctx.program(vertex_shader=_FULL_VS,
                                       fragment_shader=_BRIGHT_FS)
        self.blur_prog = ctx.program(vertex_shader=_FULL_VS,
                                     fragment_shader=_BLUR_FS)
        self.composite_prog = ctx.program(vertex_shader=_FULL_VS,
                                          fragment_shader=_COMPOSITE_FS)

        self.vao_circle = ctx.vertex_array(
            self.circle_prog, [(self.quad, "2f", "in_pos")])
        self.vao_arc = ctx.vertex_array(
            self.arc_prog, [(self.quad, "2f", "in_pos")])
        self.vao_tex = ctx.vertex_array(
            self.tex_prog, [(self.quad, "2f", "in_pos")])
        self.full_quad = ctx.buffer(np.array(
            [-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.vao_bright = ctx.vertex_array(
            self.bright_prog, [(self.full_quad, "2f", "in_pos")])
        self.vao_blur = ctx.vertex_array(
            self.blur_prog, [(self.full_quad, "2f", "in_pos")])
        self.vao_composite = ctx.vertex_array(
            self.composite_prog, [(self.full_quad, "2f", "in_pos")])

        self.scene_tex = self._float_texture(self.width, self.height)
        self.scene_fbo = ctx.framebuffer([self.scene_tex])
        self.half_w = max(1, self.width // 2)
        self.half_h = max(1, self.height // 2)
        self.bloom_a = self._float_texture(self.half_w, self.half_h)
        self.bloom_b = self._float_texture(self.half_w, self.half_h)
        self.bloom_fbo_a = ctx.framebuffer([self.bloom_a])
        self.bloom_fbo_b = ctx.framebuffer([self.bloom_b])
        self.final_tex = ctx.texture((self.width, self.height), 4)
        self.final_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.final_fbo = ctx.framebuffer([self.final_tex])

        self._text_cache = {}
        self._cd_key = None
        self._cd_tex = None
        self._cd_size = None
        self._released = False

    def release(self):
        """Release every GL object and the standalone context (idempotent)."""
        if getattr(self, "_released", False):
            return
        self._released = True
        ctx = getattr(self, "ctx", None)
        for texture in list(getattr(self, "_text_cache", {}).values()):
            try:
                texture.release()
            except Exception:
                pass
        self._text_cache = {}
        cd_tex = getattr(self, "_cd_tex", None)
        if cd_tex is not None:
            try:
                cd_tex.release()
            except Exception:
                pass
            self._cd_tex = None
        for name in ("vao_circle", "vao_arc", "vao_tex", "vao_bright",
                     "vao_blur", "vao_composite", "quad", "full_quad",
                     "circle_prog", "arc_prog", "tex_prog", "poly_prog",
                     "solid_prog", "bright_prog", "blur_prog",
                     "composite_prog", "scene_fbo", "scene_tex",
                     "bloom_fbo_a", "bloom_fbo_b", "bloom_a", "bloom_b",
                     "final_fbo", "final_tex"):
            obj = getattr(self, name, None)
            if obj is None:
                continue
            try:
                obj.release()
            except Exception:
                pass
            try:
                setattr(self, name, None)
            except Exception:
                pass
        if ctx is not None:
            try:
                ctx.release()
            except Exception:
                pass
            self.ctx = None

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    # -- low level ---------------------------------------------------------

    def _float_texture(self, width, height):
        texture = self.ctx.texture((width, height), 4, dtype="f2")
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        texture.repeat_x = False
        texture.repeat_y = False
        return texture

    def _rgba_texture(self, rgba):
        texture = self.ctx.texture((rgba.shape[1], rgba.shape[0]), 4,
                                   data=np.ascontiguousarray(rgba).tobytes())
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        texture.repeat_x = False
        texture.repeat_y = False
        return texture

    def _additive(self):
        self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)

    def _alpha_blend(self):
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    def _viewport(self):
        return (float(self.width), float(self.height))

    def _circle(self, x, y, radius, color, alpha=1.0, halo=0.35):
        if radius <= 0.0:
            return
        prog = self.circle_prog
        prog["u_viewport"].value = self._viewport()
        prog["u_center"].value = (float(x), float(y))
        half = max(radius * 2.2 + 2.0, radius + 10.0)
        prog["u_half"].value = (half, half)
        prog["u_radius"].value = float(radius)
        prog["u_color"].value = _norm(color)
        prog["u_alpha"].value = float(alpha)
        prog["u_halo"].value = float(halo)
        self.vao_circle.render(moderngl.TRIANGLE_STRIP)

    def _arc(self, cx, cy, radius, thickness, start, span, color,
             alpha=1.0, halo=0.5, color2=None, gradient=0.0):
        prog = self.arc_prog
        prog["u_viewport"].value = self._viewport()
        prog["u_center"].value = (float(cx), float(cy))
        half = radius + max(thickness * 6.0, 12.0)
        prog["u_half"].value = (half, half)
        prog["u_radius"].value = float(radius)
        prog["u_thickness"].value = float(max(0.6, thickness))
        prog["u_start"].value = float(start)
        prog["u_span"].value = float(span)
        prog["u_color"].value = _norm(color)
        prog["u_color2"].value = _norm(color2 if color2 is not None else color)
        prog["u_gradient"].value = float(gradient)
        prog["u_alpha"].value = float(alpha)
        prog["u_halo"].value = float(halo)
        self.vao_arc.render(moderngl.TRIANGLE_STRIP)

    def _polygons(self, polygons):
        """polygons: list of (points, alpha). All share the stained-glass gradient."""
        if not polygons:
            return
        vertices = []
        for points, alpha in polygons:
            if len(points) < 3:
                continue
            first = points[0]
            for index in range(1, len(points) - 1):
                for point in (first, points[index], points[index + 1]):
                    vertices.append((point[0], point[1], float(alpha)))
        if not vertices:
            return
        data = np.asarray(vertices, dtype="f4")
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(
            self.poly_prog, [(vbo, "2f 1f", "in_pos", "in_alpha")])
        prog = self.poly_prog
        prog["u_viewport"].value = self._viewport()
        prog["u_top"].value = _norm((255, 70, 225))
        prog["u_bottom"].value = _norm((185, 255, 95))
        cy = self.height / 2.0
        r_max = min(self.width, self.height) * 0.45
        prog["u_range"].value = (cy - r_max, cy + r_max)
        prog["u_alpha"].value = 1.0
        vao.render(moderngl.TRIANGLES)
        vao.release()
        vbo.release()

    def _solid(self, vertices, color=(255, 255, 255), alpha=1.0):
        if not vertices:
            return
        data = np.asarray(vertices, dtype="f4")
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(
            self.solid_prog, [(vbo, "2f", "in_pos")])
        prog = self.solid_prog
        prog["u_viewport"].value = self._viewport()
        prog["u_color"].value = _norm(color)
        prog["u_alpha"].value = float(alpha)
        vao.render(moderngl.TRIANGLES)
        vao.release()
        vbo.release()

    def _segments(self, segments, width=1.5, color=(255, 255, 255), alpha=1.0):
        vertices = []
        for x1, y1, x2, y2 in segments:
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            if length < 1e-4:
                continue
            nx, ny = -dy / length * width * 0.5, dx / length * width * 0.5
            ax, ay = x1 + nx, y1 + ny
            bx, by = x1 - nx, y1 - ny
            cx_, cy_ = x2 + nx, y2 + ny
            dx_, dy_ = x2 - nx, y2 - ny
            vertices.extend([(ax, ay), (bx, by), (cx_, cy_),
                             (bx, by), (dx_, dy_), (cx_, cy_)])
        self._solid(vertices, color, alpha)

    def _texture(self, rgba, center, alpha=1.0, boost=1.0):
        if rgba is None:
            return
        texture = self._rgba_texture(rgba)
        half = (rgba.shape[1] / 2.0, rgba.shape[0] / 2.0)
        prog = self.tex_prog
        prog["u_viewport"].value = self._viewport()
        prog["u_center"].value = (float(center[0]), float(center[1]))
        prog["u_half"].value = (float(half[0]), float(half[1]))
        prog["u_alpha"].value = float(alpha)
        prog["u_boost"].value = float(boost)
        texture.use(0)
        prog["u_tex"].value = 0
        self.vao_tex.render(moderngl.TRIANGLE_STRIP)
        texture.release()

    def _label(self, text, size, center):
        from moments import retention as ret
        key = (str(text), int(size))
        texture = self._text_cache.get(key)
        if texture is None:
            rgba = ret._label_rgba(str(text), max(8, int(size)),
                                   (255, 255, 255))
            texture = self._rgba_texture(rgba)
            self._text_cache[key] = texture
            if len(self._text_cache) > 48:
                old_key = next(iter(self._text_cache))
                self._text_cache.pop(old_key).release()
        prog = self.tex_prog
        prog["u_viewport"].value = self._viewport()
        half_w = texture.width / 2.0
        half_h = texture.height / 2.0
        prog["u_center"].value = (float(center[0]), float(center[1]))
        prog["u_half"].value = (half_w, half_h)
        prog["u_alpha"].value = 1.0
        prog["u_boost"].value = 1.0
        texture.use(0)
        prog["u_tex"].value = 0
        self.vao_tex.render(moderngl.TRIANGLE_STRIP)

    def _ball(self, ball, color=None):
        radius = max(1.0, float(ball["r"]))
        x, y = float(ball["x"]), float(ball["y"])
        base = color or ball.get("color", (0, 229, 255))
        self._circle(x, y, radius * 1.9, base, 0.18, 0.6)
        self._circle(x, y, radius, base, 1.0, 0.0)
        self._arc(x, y, radius * 0.92, max(1.0, radius * 0.12),
                  0.0, TAU, _lighter(base), 1.0, 0.0)
        self._circle(x - radius * 0.32, y - radius * 0.34,
                     radius * 0.34, (255, 255, 255), 1.0, 0.0)

    # -- frame handling ----------------------------------------------------

    def _begin(self):
        self.ctx.enable(moderngl.BLEND)
        self.scene_fbo.use()
        self.scene_fbo.clear(0.0, 0.0, 0.0, 1.0)
        self._additive()

    def _finish(self):
        self.ctx.disable(moderngl.BLEND)
        # bright pass -> half resolution
        self.bloom_fbo_a.use()
        self.bloom_fbo_a.clear(0.0, 0.0, 0.0, 1.0)
        self.scene_tex.use(0)
        self.bright_prog["u_tex"].value = 0
        self.bright_prog["u_threshold"].value = 0.85
        self.vao_bright.render(moderngl.TRIANGLE_STRIP)
        # horizontal blur
        self.bloom_fbo_b.use()
        self.bloom_fbo_b.clear(0.0, 0.0, 0.0, 1.0)
        self.bloom_a.use(0)
        self.blur_prog["u_tex"].value = 0
        self.blur_prog["u_dir"].value = (1.0 / self.half_w, 0.0)
        self.vao_blur.render(moderngl.TRIANGLE_STRIP)
        # vertical blur
        self.bloom_fbo_a.use()
        self.bloom_fbo_a.clear(0.0, 0.0, 0.0, 1.0)
        self.bloom_b.use(0)
        self.blur_prog["u_tex"].value = 0
        self.blur_prog["u_dir"].value = (0.0, 1.0 / self.half_h)
        self.vao_blur.render(moderngl.TRIANGLE_STRIP)
        # composite
        self.final_fbo.use()
        self.final_fbo.clear(0.0, 0.0, 0.0, 1.0)
        self.scene_tex.use(0)
        self.bloom_a.use(1)
        self.composite_prog["u_scene"].value = 0
        self.composite_prog["u_bloom"].value = 1
        self.composite_prog["u_intensity"].value = 0.22
        self.vao_composite.render(moderngl.TRIANGLE_STRIP)
        data = self.final_fbo.read(components=3)
        frame = np.frombuffer(data, dtype=np.uint8).reshape(
            self.height, self.width, 3)
        return frame[::-1].copy()

    # -- styles ------------------------------------------------------------

    def render(self, state):
        kind = state.get("kind", "rings")
        if kind == "countdown":
            return self._countdown(state)
        if kind == "multiplier":
            return self._multiplier(state)
        return self._rings(state)

    def _rings(self, state):
        self._begin()
        w, h = self.width, self.height
        cx, cy = w / 2.0, h / 2.0
        min_dim = float(min(w, h))
        tunnel = state.get("kind") == "tunnel"
        thickness = max(1.0, min_dim * (0.006 * 0.45 if tunnel else 0.006))
        for ring in state.get("rings", ()):
            start = math.radians((ring["gap_center"] + ring["gap_width"] * 0.5) % 360.0)
            span = math.radians(360.0 - ring["gap_width"])
            self._arc(cx, cy, ring["radius"], thickness, start, span,
                      ring["color"], 1.0, 0.35)
        trail = state.get("trail", ())
        ball = state["ball"]
        ball_r = state.get("ball_r", 4.0)
        color = (70, 170, 255) if tunnel else (0, 229, 255)
        for index, (x, y) in enumerate(trail):
            fade = (index + 1.0) / max(1, len(trail))
            radius = ball_r * (0.28 + 0.55 * fade)
            self._circle(x, y, radius, color, 0.10 + 0.55 * fade, 0.0)
        for spark in state.get("particles", ()):
            fade = max(0.0, spark["life"] / spark["total"])
            self._circle(spark["x"], spark["y"], max(1.0, ball_r * 0.2 * fade),
                         spark["color"], 0.4 + 0.6 * fade, 0.4)
        self._circle(ball["x"], ball["y"], ball_r * 2.1, color, 0.2, 0.8)
        self._circle(ball["x"], ball["y"], ball_r, (170, 240, 255), 1.0, 0.25)
        self._circle(ball["x"], ball["y"], max(1.0, ball_r * 0.72),
                     (255, 255, 255), 1.0, 0.0)
        return self._finish()

    def _countdown(self, state):
        self._begin()
        from moments import retention as ret
        w, h = self.width, self.height
        cx, cy = w / 2.0, h / 2.0
        min_dim = float(min(w, h))
        key = (state.get("cache_token"), state.get("round_id"),
               state.get("mask_revision"))
        if key != self._cd_key:
            rgba, origin = ret._countdown_ring_rgba(w, h, cx, cy, state)
            if rgba is not None:
                if self._cd_tex is None or self._cd_size != (rgba.shape[1], rgba.shape[0]):
                    if self._cd_tex is not None:
                        self._cd_tex.release()
                    self._cd_tex = self._rgba_texture(rgba)
                    self._cd_size = (rgba.shape[1], rgba.shape[0])
                else:
                    self._cd_tex.write(np.ascontiguousarray(rgba).tobytes())
                self._cd_key = key
        if self._cd_tex is not None:
            half_w, half_h = self._cd_size[0] / 2.0, self._cd_size[1] / 2.0
            # origin is stored alongside the key by recomputing from geometry
            origin_x = max(0, int(cx - state["ring"]["outer"]) - 3)
            origin_y = max(0, int(cy - state["ring"]["outer"]) - 3)
            self._alpha_blend()
            self._texture_from_tex(self._cd_tex, (origin_x + half_w,
                                                  origin_y + half_h),
                                   (half_w, half_h), 1.0, 1.25)
        self._additive()
        ball = state["ball"]
        ball_r = state.get("ball_r", 4.0)
        color = state.get("ball_color", (185, 245, 255))
        for index, (x, y) in enumerate(state.get("trail", ())):
            fade = (index + 1.0) / max(1, len(state["trail"]))
            radius = ball_r * (0.22 + 0.95 * fade)
            self._circle(x, y, radius, color, 0.08 + 0.58 * fade, 0.5)
        for spark in state.get("flashes", ()):
            fade = max(0.0, spark["life"] / spark["total"])
            self._circle(spark["x"], spark["y"],
                         max(1.0, ball_r * (0.5 + 0.8 * fade)),
                         spark["color"], 0.25 + 0.45 * fade, 0.7)
        for spark in state.get("particles", ()):
            fade = max(0.0, spark["life"] / spark["total"])
            self._circle(spark["x"], spark["y"],
                         max(1.0, ball_r * 0.2 * fade), spark["color"],
                         0.35 + 0.65 * fade, 0.3)
        self._alpha_blend()
        self._label(str(state["count"]), int(min_dim * 0.30), (cx, cy))
        self._additive()
        self._circle(ball["x"], ball["y"], ball_r * 2.5, color, 0.2, 0.9)
        self._circle(ball["x"], ball["y"], ball_r * 1.25, color, 1.0, 0.2)
        self._circle(ball["x"], ball["y"], ball_r, (255, 255, 255), 1.0, 0.0)
        return self._finish()

    def _texture_from_tex(self, texture, center, half, alpha=1.0, boost=1.0):
        prog = self.tex_prog
        prog["u_viewport"].value = self._viewport()
        prog["u_center"].value = (float(center[0]), float(center[1]))
        prog["u_half"].value = (float(half[0]), float(half[1]))
        prog["u_alpha"].value = float(alpha)
        prog["u_boost"].value = float(boost)
        texture.use(0)
        prog["u_tex"].value = 0
        self.vao_tex.render(moderngl.TRIANGLE_STRIP)

    def _multiplier(self, state):
        self._begin()
        from moments import retention as ret
        w, h = self.width, self.height
        cx, cy = w / 2.0, h / 2.0
        min_dim = float(min(w, h))
        r_max = min(w, h) * 0.45
        self._arc(cx, cy, r_max, max(1.0, min_dim * 0.004), 0.0, TAU,
                  (0, 229, 255), 1.0, 0.85,
                  color2=(255, 64, 220), gradient=1.0)
        thickness = max(1.0, min_dim * 0.0065)
        for arc in state.get("arcs", ()):
            start = math.radians(arc["start"])
            span = math.radians(arc["span"])
            self._arc(cx, cy, arc["radius"], thickness, start, span,
                      arc["color"], 1.0, 0.55)
            for edge in (start, start + span):
                self._circle(cx + math.cos(edge) * arc["radius"],
                             cy + math.sin(edge) * arc["radius"],
                             thickness * 1.35, _lighter(arc["color"]),
                             1.0, 0.5)
        for ball in state.get("balls", ()):
            self._ball(ball)

        glass = state.get("glass", ())
        fade = state.get("glass_fade", 1.0)
        fills = []
        segments = []
        for fragment in glass:
            if fragment["state"] in ("intact", "cracked"):
                opacity = fragment["alpha"] * fade
                fills.append((ret._glass_original(fragment), opacity))
                if fragment["state"] == "cracked":
                    for line in ret._glass_crack_lines(fragment):
                        segments.extend(_polyline_segments(line))
            elif fragment["state"] == "falling":
                opacity = min(0.55, fragment["alpha"] * 1.6) * \
                    fragment["fade"] * fade
                outline = ret._glass_outline(fragment)
                fills.append((outline, opacity))
                segments.extend(_polyline_segments(outline + [outline[0]],
                                                  close=False))
                for line in ret._glass_crack_lines(fragment):
                    segments.extend(_polyline_segments(line))
        self._alpha_blend()
        self._polygons(fills)
        seam_alpha = 0.55 * max(0.0, min(1.0, fade))
        self._segments([(cx, cy - r_max, cx, cy + r_max)], 1.2,
                       (232, 242, 255), seam_alpha)
        if segments:
            self._segments(segments, 1.4, (245, 250, 255), 0.9)
        chips = ret._visible_multipliers(state)
        self._additive()
        for chip in chips:
            self._circle(chip["x"], chip["y"], chip["radius"] * 1.8,
                         chip["color"], 0.18, 0.7)
            self._circle(chip["x"], chip["y"], chip["radius"],
                         _shade(chip["color"], 0.32), 0.9, 0.0)
            self._arc(chip["x"], chip["y"], chip["radius"], 1.6,
                      0.0, TAU, chip["color"], 1.0, 0.0)
        self._alpha_blend()
        for chip in chips:
            self._label(chip["label"], int(chip["radius"] * 1.25),
                        (chip["x"], chip["y"]))
        self._additive()
        for spark in state.get("glass_particles", ()):
            fade_ = max(0.0, spark["life"] / spark["total"])
            self._circle(spark["x"], spark["y"], 2.0 + 2.5 * fade_,
                         spark["color"], 0.45 + 0.55 * fade_, 0.6)
        return self._finish()


def _polyline_segments(points, close=False):
    segments = []
    for index in range(1, len(points)):
        segments.append((points[index - 1][0], points[index - 1][1],
                         points[index][0], points[index][1]))
    if close and len(points) > 2:
        segments.append((points[-1][0], points[-1][1],
                         points[0][0], points[0][1]))
    return segments


def _shade(color, factor):
    return tuple(max(0, min(255, int(round(channel * factor))))
                 for channel in color[:3])


def _lighter(color):
    return _shade(color, 1.35)
