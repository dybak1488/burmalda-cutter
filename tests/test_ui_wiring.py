"""Тесты связки UI ↔ process_video.

Gradio передаёт значения виджетов позиционно, поэтому список inputs=[...] обязан
совпадать с сигнатурой process_video один к одному. Ошибка в этом месте не ломает
запуск: она подставляет bool в строковый параметр и падает уже в середине пайплайна,
поэтому связка проверяется отдельно.
"""

import inspect
import unittest
from unittest import mock

import app

# (имя параметра process_video, ожидаемый класс виджета Gradio)
EXPECTED_WIRING = [
    ("video_file", "File"),
    ("local_path_input", "Textbox"),
    ("juicy_threshold", "Slider"),
    ("target_length", "Slider"),
    ("margin_v", "Number"),
    ("max_clips", "Number"),
    ("range_start_input", "Textbox"),
    ("range_end_input", "Textbox"),
    ("clip_format", "Dropdown"),
    ("crop_offset", "Dropdown"),
    ("layout_mode", "Dropdown"),
    ("webcam_pos", "Dropdown"),
    ("webcam_height_pct", "Slider"),
    ("webcam_zoom", "Slider"),
    ("webcam_offset_x", "Slider"),
    ("webcam_offset_y", "Slider"),
    ("webcam_face_center", "Checkbox"),
    ("subtitle_style", "Dropdown"),
    ("subtitle_font_size", "Slider"),
    ("whisper_language", "Dropdown"),
    ("use_llm", "Checkbox"),
    ("llm_provider", "Dropdown"),
    ("llm_model", "Textbox"),
    ("llm_base_url", "Textbox"),
    ("llm_key_input", "Textbox"),
    ("llm_vision", "Checkbox"),
    ("uniquify", "Checkbox"),
    ("burn_hook_title", "Checkbox"),
    ("viral_hooks", "Checkbox"),
    ("retention_style", "Dropdown"),
    ("tg_enabled", "Checkbox"),
    ("tg_bot_token", "Textbox"),
    ("tg_chat_id", "Textbox"),
    ("midroll_enabled", "Checkbox"),
    ("midroll_path", "Textbox"),
]


def click_inputs(fn_name="process_video"):
    """Виджеты, реально поданные в событие клика для указанной функции."""
    fns = app.demo.fns
    entries = fns.values() if hasattr(fns, "values") else fns
    for entry in entries:
        if getattr(entry.fn, "__name__", "") == fn_name or entry.fn is app.process_video:
            return list(entry.inputs)
    raise AssertionError("в demo нет события с fn=%s" % fn_name)


class FakeProgress:
    def __call__(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class ProcessVideoSignatureTests(unittest.TestCase):
    def test_signature_matches_expected_wiring(self):
        params = [name for name in inspect.signature(app.process_video).parameters
                  if name != "progress"]
        self.assertEqual(params, [name for name, _widget in EXPECTED_WIRING])

    def test_click_inputs_match_signature_position_by_position(self):
        params = [name for name in inspect.signature(app.process_video).parameters
                  if name != "progress"]
        widgets = click_inputs()
        self.assertEqual(len(widgets), len(params),
                         "у process_video %d параметров, а в inputs=%d виджетов"
                         % (len(params), len(widgets)))
        wiring = [(name, type(widget).__name__) for name, widget in zip(params, widgets)]
        self.assertEqual(wiring, EXPECTED_WIRING)

    def test_boolean_widgets_sit_on_boolean_parameters(self):
        params = [name for name in inspect.signature(app.process_video).parameters
                  if name != "progress"]
        widgets = click_inputs()
        for name, widget in zip(params, widgets):
            if type(widget).__name__ == "Checkbox":
                self.assertIn(name, {"webcam_face_center", "use_llm", "llm_vision", "uniquify",
                                     "burn_hook_title", "viral_hooks", "tg_enabled",
                                     "midroll_enabled"},
                              "чекбокс подан в параметр %r" % name)
            if name in {"webcam_face_center", "use_llm", "llm_vision", "uniquify", "burn_hook_title",
                       "viral_hooks", "tg_enabled", "midroll_enabled"}:
                self.assertEqual(type(widget).__name__, "Checkbox",
                                 "в параметр %r подан %s" % (name, type(widget).__name__))

    def test_language_dropdown_is_wired_to_the_language_parameter(self):
        params = [name for name in inspect.signature(app.process_video).parameters
                  if name != "progress"]
        widgets = click_inputs()
        widget = widgets[params.index("whisper_language")]
        self.assertEqual(type(widget).__name__, "Dropdown")
        self.assertEqual(widget.label, "Язык распознавания Whisper")


class ProcessVideoCallTests(unittest.TestCase):
    """Позиционный вызов так, как его делает Gradio: значения должны остаться на местах."""

    def run_pipeline(self, **overrides):
        captured = {}

        def fake_resolve(video_input, local_path_input):
            captured["video_input"] = video_input
            captured["local_path_input"] = local_path_input
            return "", "стоп-тест"

        args = dict(
            video_file=None,
            local_path_input=r"C:\videos\clip.mp4",
            juicy_threshold=75,
            target_length=40,
            margin_v=420,
            max_clips=0,
            range_start_input="",
            range_end_input="",
            clip_format="9:16",
            crop_offset="Авто-трекинг",
            layout_mode="Обычный кроп",
            webcam_pos="Верхний левый угол",
            webcam_height_pct=30,
            webcam_zoom=1.35,
            webcam_offset_x=0,
            webcam_offset_y=0,
            webcam_face_center=False,
            subtitle_style="Hormozi (жёлтый акцент)",
            subtitle_font_size=68,
            whisper_language="Русский (ru)",
            use_llm=True,
            llm_provider="Groq — llama-3.3-70b (бесплатно)",
            llm_model="llama-3.3-70b-versatile",
            llm_base_url="https://api.groq.com/openai/v1/chat/completions",
            llm_key_input="key",
            llm_vision=False,
            uniquify=False,
            burn_hook_title=False,
            viral_hooks=False,
            retention_style=app.PRESET_FALLBACKS["retention_style"],
        )
        args.update(overrides)
        with mock.patch.object(app, "resolve_video_source", side_effect=fake_resolve):
            generator = app.process_video(**args, progress=FakeProgress())
            message, files = next(generator)
            generator.close()
        return message, files, captured

    def test_values_arrive_in_the_right_parameters(self):
        message, files, captured = self.run_pipeline()
        self.assertEqual(message, "стоп-тест")
        self.assertEqual(files, [])
        self.assertIsNone(captured["video_input"])
        self.assertEqual(captured["local_path_input"], r"C:\videos\clip.mp4")

    def test_bool_in_a_text_slot_no_longer_crashes(self):
        # именно так выглядел сдвиг: булево значение приезжало в строковый параметр
        message, _files, _captured = self.run_pipeline(
            llm_provider=True, llm_model=False, subtitle_style=None, whisper_language=False)
        self.assertEqual(message, "стоп-тест")

    def test_unknown_language_label_falls_back_to_the_default(self):
        self.assertEqual(app.WHISPER_LANGUAGE_CHOICES.get("False", app.WHISPER_LANGUAGE), "ru")


if __name__ == "__main__":
    unittest.main()
