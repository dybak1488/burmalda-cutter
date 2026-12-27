"""Static layout constants shared by the app facade, preview and renderer."""

FORMAT_RESOLUTIONS = {
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}

# Wide frames already contain the streamer overlay next to the game picture, so the
# "webcam on top" layout would show the same face twice. These formats always use a
# plain crop, whatever layout_mode says.
WIDE_FORMATS = ("1:1", "16:9")

# Layout modes. The blur-square mode is 9:16-only: a blurred full-height backdrop,
# the webcam on top and a centred 1:1 game square right under it. The centre mode
# keeps the whole 16:9 picture, scales it to the canvas width and centres it over a
# blurred backdrop, leaving the strip below for subtitles.
LAYOUT_PLAIN = "Обычный кроп"
LAYOUT_WEBCAM_TOP = "Вебка сверху"
LAYOUT_WEBCAM_SQUARE_BLUR = "Вебка сверху + 1:1 (блюр)"
LAYOUT_CENTER_16_9_BLUR = "16:9 по центру (блюр)"
LAYOUT_RETENTION_RINGS = "Кадр + залипалка"
LAYOUT_WEBCAM_RETENTION_RINGS = "Вебка + залипалка"
# Labels saved in presets/recipes before the "(кольца)" suffix was retired.
LEGACY_LAYOUT_ALIASES = {
    "Кадр + залипалка (кольца)": LAYOUT_RETENTION_RINGS,
    "Вебка + залипалка (кольца)": LAYOUT_WEBCAM_RETENTION_RINGS,
}
LAYOUT_BLUR_SIGMA = 25
LAYOUT_BLUR_BRIGHTNESS = -0.08
LAYOUT_CENTER_ASPECT = 16.0 / 9.0       # game picture is centred as a 16:9 band
LAYOUT_RETENTION_MAIN_PCT = 0.62        # share of the height kept for the stream

# thin band between the webcam block and the game picture in the "webcam on top" layout
SEPARATOR_HEIGHT = 4
SEPARATOR_COLOR = "0x0f172a"
