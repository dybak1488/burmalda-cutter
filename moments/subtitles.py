"""ASS subtitle generation: styles, phrase grouping and karaoke rendering."""

from moments import _bridge
from moments.subtitle_dictionary import corrected_words


SUBTITLE_PRESETS = {
    "Hormozi (жёлтый акцент)": {
        "font": "Arial Black",
        "primary": "&H00FFFFFF",
        "accent": "&H0000FFFF",
        "outline_width": 5,
        "shadow": 3,
        "pop": True,
    },
    "Неон (зелёный акцент)": {
        "font": "Arial Black",
        "primary": "&H00FFFFFF",
        "accent": "&H0014FF39",
        "outline_width": 5,
        "shadow": 2,
        "pop": True,
    },
    "Чистый белый с тенью": {
        "font": "Arial",
        "primary": "&H00FFFFFF",
        "accent": "&H00FFFFFF",
        "outline_width": 4,
        "shadow": 4,
        "pop": False,
    },
}

DEFAULT_SUBTITLE_STYLE = "Hormozi (жёлтый акцент)"


def _active_dictionary():
    """Current run's dictionary rules, resolved through the app facade."""
    getter = _bridge.resolve("_active_dictionary", None)
    if callable(getter):
        try:
            return getter()
        except Exception:
            return {}
    return {}


def format_ass_timestamp(seconds: float) -> str:
    """Formats seconds to ASS timestamp H:MM:SS.cs"""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centisecs = int(round((seconds - int(seconds)) * 100))
    if centisecs == 100:
        centisecs = 99
    return f"{hrs}:{mins:02d}:{secs:02d}.{centisecs:02d}"


def _group_subtitle_phrases(words, max_chars, max_duration=4.0):
    """Splits words into phrases of at most two lines, breaking on punctuation or duration."""
    phrases = []
    current = []
    limit = max_chars * 2
    for word in words:
        if current:
            prospective = " ".join(w["word"] for w in current + [word])
            duration = word["end"] - current[0]["start"]
            if len(prospective) > limit or duration > max_duration:
                phrases.append(current)
                current = []
        current.append(word)
        if word["word"].rstrip().endswith((".", "!", "?", "…", ":", ";")):
            phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    return phrases


def _wrap_phrase_lines(words, max_chars):
    """Chooses the most balanced 1-2 line split so long Russian words stay inside the frame."""
    total = len(" ".join(w["word"] for w in words))
    if len(words) <= 1 or total <= max_chars:
        return [list(words)]

    best_score = None
    best_split = None
    for split in range(1, len(words)):
        first = " ".join(w["word"] for w in words[:split])
        second = " ".join(w["word"] for w in words[split:])
        if not second:
            continue
        score = max(len(first), len(second))
        if first.endswith(("-", "—")) or second.startswith(("-", "—")):
            score += 3
        if best_score is None or score < best_score:
            best_score = score
            best_split = split
    if best_split is None:
        return [list(words)]
    return [list(words[:best_split]), list(words[best_split:])]


def _ass_escape_text(text):
    """Escape ASS service characters so Whisper cannot inject override blocks.

    `{...}` is an override block (its text is swallowed) and `\\N`, `\\n`, `\\h` are line
    commands; `\\` itself is escaped first so the added backslashes are literal too.
    """
    return str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _render_karaoke_text(lines, accent_index, preset):
    """ASS text where only the currently spoken word is accent-coloured and pops."""
    counter = 0
    rendered_lines = []
    for line in lines:
        parts = []
        for word in line:
            text = _ass_escape_text(word["word"].upper())
            if counter == accent_index:
                pop = "\\fscx112\\fscy112\\t(0,110,\\fscx100\\fscy100)" if preset["pop"] else ""
                parts.append("{\\1c%s%s}%s{\\1c%s}" % (preset["accent"], pop, text, preset["primary"]))
            else:
                parts.append(text)
            counter += 1
        rendered_lines.append(" ".join(parts))
    return "\\N".join(rendered_lines)


def create_ass_subtitles(words, start_t, end_t, output_ass_path, margin_v=420, target_w=1080,
                         target_h=1920, style_name=None, font_size=None,
                         hook_title: str = "", burn_hook_title: bool = False,
                         scale_height: int = None):
    """Builds a karaoke ASS file: 1-2 short lines per phrase, the spoken word highlighted.

    With burn_hook_title the LLM clip title is also drawn in the upper part of the frame
    as a bold centred hook for the first four seconds (or the whole clip if shorter).

    ``target_h`` is the real height of the frame libass renders into (a retention top
    panel is shorter than the full video). ``scale_height`` keeps typography relative to
    the full canvas so text does not shrink when the ASS is burned into a smaller panel.
    """
    presets = _bridge.resolve("SUBTITLE_PRESETS", SUBTITLE_PRESETS)
    default_style = _bridge.resolve("DEFAULT_SUBTITLE_STYLE", DEFAULT_SUBTITLE_STYLE)
    preset = presets.get(style_name) or presets[default_style]

    clip_words = corrected_words([w for w in words if w["end"] > start_t and w["start"] < end_t],
                                 _active_dictionary())

    layout_scale = max(1, int(target_h)) / 1920.0
    font_scale = max(1, int(scale_height or target_h)) / 1920.0
    base_font_size = float(font_size) if font_size else 68.0
    scaled_fontsize = max(24, int(round(base_font_size * font_scale)))
    scaled_margin_v = max(20, int(round(float(margin_v) * layout_scale)))

    # ~0.6 em per uppercase Cyrillic glyph keeps a line inside the frame without touching edges
    usable_width = max(200.0, target_w - 2 * max(12.0, 24.0 * font_scale))
    max_chars = int(usable_width / max(8.0, 0.60 * scaled_fontsize))
    max_chars = max(12, min(22, max_chars))

    hook_text = _ass_escape_text(str(hook_title or "").strip().upper())
    hook_enabled = bool(burn_hook_title and hook_text)
    hook_style = ""
    if hook_enabled:
        hook_margin = max(20, int(round(120 * layout_scale)))
        hook_style = (
            f"Style: HookTitle,{preset['font']},{scaled_fontsize},{preset['primary']},"
            f"{preset['primary']},&H00000000,&H90000000,-1,0,0,0,100,100,0,0,3,4,2,8,"
            f"40,40,{hook_margin},1"
        )

    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {target_w}
PlayResY: {target_h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{preset["font"]},{scaled_fontsize},{preset["primary"]},{preset["primary"]},&H00000000,&H50000000,-1,0,0,0,100,100,0,0,1,{preset["outline_width"]},{preset["shadow"]},2,30,30,{scaled_margin_v},1
{hook_style}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    clip_duration = end_t - start_t
    events = []
    if hook_enabled:
        hook_end = min(4.0, max(0.0, clip_duration))
        events.append(
            f"Dialogue: 0,{format_ass_timestamp(0.0)},{format_ass_timestamp(hook_end)},"
            f"HookTitle,,0,0,0,,{hook_text}"
        )

    for phrase in _group_subtitle_phrases(clip_words, max_chars):
        lines = _wrap_phrase_lines(phrase, max_chars)
        for index, word in enumerate(phrase):
            seg_start = max(0.0, word["start"] - start_t)
            if index + 1 < len(phrase):
                seg_end = phrase[index + 1]["start"] - start_t
            else:
                seg_end = phrase[-1]["end"] - start_t
            seg_end = min(clip_duration, seg_end)
            if seg_end <= seg_start:
                seg_end = min(clip_duration, seg_start + 0.12)
            if seg_end <= 0:
                continue
            text = _render_karaoke_text(lines, index, preset)
            events.append(
                f"Dialogue: 0,{format_ass_timestamp(seg_start)},{format_ass_timestamp(seg_end)},Default,,0,0,0,,{text}"
            )

    with open(output_ass_path, "w", encoding="utf-8", errors="replace") as f:
        f.write(ass_header + "\n".join(events))
