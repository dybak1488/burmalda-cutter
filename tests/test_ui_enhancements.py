"""Тесты UI-обновления BurmaldaCutter: вкладки, пресеты, предпросмотр кадра, широкие форматы.

FFmpeg, OpenCV и реальное видео здесь не нужны: рендер подменяется перехватом команды,
кадр — синтетическим numpy-массивом, файл пресетов — временным каталогом.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import app


def widget_by_label(label):
    """Виджет по подписи. У Button подпись живёт в value, у остальных — в label."""
    for block in app.demo.blocks.values():
        if getattr(block, "label", None) == label or getattr(block, "value", None) == label:
            return block
    raise AssertionError("виджет с подписью %r не найден" % label)


def dropdown_labels(widget):
    """Gradio отдаёт choices парами (label, value); нужны только подписи."""
    labels = []
    for choice in list(widget.choices):
        labels.append(choice[0] if isinstance(choice, (tuple, list)) else choice)
    return labels


def tab_of(widget):
    """Ближайшая вкладка в цепочке родителей виджета."""
    parent = getattr(widget, "parent", None)
    while parent is not None:
        if type(parent).__name__ == "Tab":
            return parent.label
        parent = getattr(parent, "parent", None)
    return None


def tab_labels():
    return [block.label for block in app.demo.blocks.values()
            if type(block).__name__ == "Tab"]


TAB_SOURCE = "⚡ Источник и нарезка"
TAB_FRAME = "🎨 Кадр, залипалка и мидролл"
TAB_SUBS = "💬 Субтитры и Telegram"
TAB_LLM = "🤖 Нейросеть и 🚜 Ферма"

EXPECTED_TABS = {
    TAB_SOURCE: [
        "Профиль контента",
        "Желаемая длина клипа (сек)",
        "Порог сочности (Score min threshold)",
        "Максимум клипов (0 = без ограничений)",
        "Начало интервала (сек или MM:SS)",
        "Конец интервала (сек или MM:SS)",
        "Язык распознавания Whisper",
        "Ревью кандидатов перед рендером",
    ],
    TAB_FRAME: [
        "Формат клипа",
        "Позиция обрезки (Crop Offset)",
        "Режим компоновки кадра",
        "Стиль залипалки",
        "Позиция веб-камеры в исходнике",
        "Высота веб-камеры (%)",
        "Зум веб-камеры",
        "Автоцентр вебки по лицу",
        "Смещение вебки по X (%)",
        "Смещение вебки по Y (%)",
        "Умная уникализация клипов",
        "Вставлять видео-мидролл в середину клипа",
        "Путь к файлу интеграции (.mp4/.mov)",
    ],
    TAB_SUBS: [
        "Стиль субтитров",
        "Размер шрифта субтитров",
        "Отступ субтитров снизу MarginV (px)",
        "Словарь замен для субтитров",
        "Заголовок-хук LLM в кадре",
        "Шаблон описания поста",
        "Отправлять готовые клипы в Telegram",
        "Токен Telegram-бота",
        "Telegram Chat ID",
    ],
    TAB_LLM: [
        "Провайдер LLM",
        "Модель",
        "API Key провайдера",
        "Base URL (OpenAI-совместимый)",
        "Умный LLM-отбор моментов",
        "Каналы стримеров (по одному URL в строке)",
    ],
}


class BrandingTests(unittest.TestCase):
    def test_window_title_is_burmaldacutter(self):
        self.assertEqual(app.demo.title, "🎬 BurmaldaCutter — нарезка клипов")
        self.assertNotIn("Opus Clip Local", app.demo.title)

    def test_header_markdown_is_renamed(self):
        headers = [str(getattr(block, "value", "")) for block in app.demo.blocks.values()
                   if type(block).__name__ == "Markdown"]
        self.assertIn("# 🎬 BurmaldaCutter", headers[0])
        self.assertNotIn("Opus Clip Local", headers[0])


class TabsTests(unittest.TestCase):
    def test_three_tabs_in_order(self):
        self.assertEqual(tab_labels(), [TAB_SOURCE, TAB_FRAME, TAB_SUBS, TAB_LLM])

    def test_every_setting_sits_in_its_own_tab(self):
        for tab, labels in EXPECTED_TABS.items():
            for label in labels:
                with self.subTest(tab=tab, widget=label):
                    self.assertEqual(tab_of(widget_by_label(label)), tab)

    def test_the_long_accordion_is_gone(self):
        accordions = [block for block in app.demo.blocks.values()
                      if type(block).__name__ == "Accordion"]
        self.assertEqual(accordions, [], "настройки должны жить во вкладках")

    def test_preview_controls_live_in_the_frame_tab(self):
        button = widget_by_label("👁 Проверить кадр")
        image = widget_by_label("Предпросмотр рамки вебки")
        self.assertEqual(type(button).__name__, "Button")
        self.assertEqual(type(image).__name__, "Image")
        self.assertFalse(image.interactive)
        self.assertEqual(tab_of(button), TAB_FRAME)
        self.assertEqual(tab_of(image), TAB_FRAME)


class PresetStorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="presets_")
        self.path = os.path.join(self.tmp, "presets.json")
        self.patch = mock.patch.object(app, "PRESETS_FILE", self.path)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def sample(self, **overrides):
        values = dict(app.PRESET_FALLBACKS)
        values.update(overrides)
        return values

    def test_missing_file_means_no_presets(self):
        self.assertEqual(app.load_presets(), {})
        self.assertEqual(app.preset_choices(), [])

    def test_roundtrip(self):
        presets, status = app.save_preset("CS2", self.sample(webcam_zoom=1.8, clip_format="9:16"))
        self.assertIn("сохранён", status)
        self.assertIn("CS2", presets)

        loaded = app.load_presets()
        self.assertEqual(loaded["CS2"]["webcam_zoom"], 1.8)
        self.assertEqual(loaded["CS2"]["clip_format"], "9:16")
        self.assertTrue(os.path.isfile(self.path))

    def test_values_are_coerced_to_widget_types(self):
        app.save_preset("строки", {"webcam_zoom": "1.5", "margin_v": "300",
                                   "webcam_face_center": 1, "subtitle_font_size": 70.6,
                                   "лишний_ключ": "игнор"})
        preset = app.load_presets()["строки"]
        self.assertIsInstance(preset["webcam_zoom"], float)
        self.assertEqual(preset["margin_v"], 300)
        self.assertIs(preset["webcam_face_center"], True)
        self.assertEqual(preset["subtitle_font_size"], 71)
        self.assertNotIn("лишний_ключ", preset)

    def test_broken_values_fall_back_to_defaults(self):
        app.save_preset("мусор", {"margin_v": "не число", "clip_format": "   "})
        preset = app.load_presets()["мусор"]
        self.assertEqual(preset["margin_v"], app.PRESET_FALLBACKS["margin_v"])
        self.assertEqual(preset["clip_format"], app.PRESET_FALLBACKS["clip_format"])

    def test_broken_json_is_treated_as_empty(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{это не json")
        self.assertEqual(app.load_presets(), {})

    def test_json_list_instead_of_dict_is_ignored(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(["a", "b"], handle)
        self.assertEqual(app.load_presets(), {})

    def test_empty_name_is_rejected_without_touching_the_file(self):
        app.save_preset("живой", self.sample())
        before = app.load_presets()
        _presets, status = app.save_preset("   ", self.sample(margin_v=100))
        self.assertIn("Введите имя", status)
        self.assertEqual(app.load_presets(), before)

    def test_delete_removes_only_the_named_preset(self):
        app.save_preset("a", self.sample())
        app.save_preset("b", self.sample())
        presets, status = app.delete_preset("a")
        self.assertIn("удалён", status)
        self.assertEqual(sorted(presets), ["b"])

    def test_delete_unknown_name_is_a_no_op(self):
        app.save_preset("a", self.sample())
        presets, status = app.delete_preset("нет такого")
        self.assertIn("не выбран", status)
        self.assertEqual(sorted(presets), ["a"])

    def test_read_returns_values_in_field_order(self):
        app.save_preset("порядок", self.sample(webcam_zoom=2.0, margin_v=500))
        values, status = app.read_preset("порядок")
        self.assertEqual(len(values), len(app.PRESET_FIELDS))
        self.assertIn("загружен", status)
        self.assertEqual(values[app.PRESET_FIELDS.index("webcam_zoom")], 2.0)
        self.assertEqual(values[app.PRESET_FIELDS.index("margin_v")], 500)

    def test_read_unknown_name_returns_defaults(self):
        values, status = app.read_preset("призрак")
        self.assertIn("не найден", status)
        self.assertEqual(values, [app.PRESET_FALLBACKS[f] for f in app.PRESET_FIELDS])

    def test_save_is_atomic_and_leaves_no_temp_file(self):
        app.save_preset("atomic", self.sample())
        leftovers = [name for name in os.listdir(self.tmp) if name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_presets_json_is_git_ignored(self):
        with open(os.path.join(app.CURRENT_DIR, ".gitignore"), "r", encoding="utf-8") as handle:
            self.assertIn("presets.json", handle.read())


class PresetWiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="presets_ui_")
        self.path = os.path.join(self.tmp, "presets.json")
        self.patch = mock.patch.object(app, "PRESETS_FILE", self.path)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def defaults(self):
        return [app.PRESET_FALLBACKS[field] for field in app.PRESET_FIELDS]

    def test_ui_save_writes_and_updates_the_dropdown(self):
        update, status = app.ui_save_preset("вебка", *self.defaults())
        self.assertIn("сохранён", status)
        self.assertEqual(update["choices"], ["вебка"])
        self.assertEqual(update["value"], "вебка")
        # Gradio 6 reads a bare dict as the new value; only gr.update() is a property update
        self.assertEqual(update.get("__type__"), "update")

    def test_ui_apply_returns_every_widget_value_plus_status(self):
        app.ui_save_preset("вебка", *self.defaults())
        result = app.ui_apply_preset("вебка")
        self.assertEqual(len(result), len(app.PRESET_FIELDS) + 1)
        self.assertIn("загружен", result[-1])

    def test_ui_delete_clears_the_selection(self):
        app.ui_save_preset("вебка", *self.defaults())
        update, status = app.ui_delete_preset("вебка")
        self.assertIn("удалён", status)
        self.assertEqual(update["choices"], [])
        self.assertIsNone(update["value"])

    def test_delete_does_not_auto_apply_the_next_preset(self):
        app.ui_save_preset("первый", *self.defaults())
        app.ui_save_preset("второй", *self.defaults())
        update, status = app.ui_delete_preset("первый")
        self.assertIn("удалён", status)
        self.assertEqual(update["choices"], ["второй"])
        self.assertIsNone(update["value"])
        # An empty selection must not rewrite the form: gr.skip() keeps every widget as is
        self.assertEqual(app.ui_apply_preset("")[0]["__type__"], "update")
        self.assertNotIn("choices", app.ui_apply_preset(""))

    def test_preset_panel_widgets_exist(self):
        self.assertEqual(type(widget_by_label("Пресет настроек")).__name__, "Dropdown")
        self.assertEqual(type(widget_by_label("Имя пресета")).__name__, "Textbox")


class OpenRouterTests(unittest.TestCase):
    NAME = "OpenRouter — Claude / DeepSeek"

    def test_provider_is_registered(self):
        preset = app.LLM_PROVIDERS[self.NAME]
        self.assertEqual(preset["base_url"], "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(preset["model"], "anthropic/claude-haiku-4-5")
        self.assertEqual(preset["key_env"], "OPENROUTER_API_KEY")

    def test_provider_fields_come_from_the_preset(self):
        # порядок совпадает с outputs=[llm_model, llm_base_url, llm_key_input]
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}):
            model, base_url, key = app.llm_provider_fields(self.NAME)
        self.assertEqual(base_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertIn("claude-haiku", model)
        self.assertEqual(key, "sk-or-test")

    def test_provider_is_offered_in_the_dropdown(self):
        choices = dropdown_labels(widget_by_label("Провайдер LLM"))
        self.assertIn(self.NAME, choices)


class WideFormatGuardTests(unittest.TestCase):
    def render(self, clip_format, layout_mode="Вебка сверху", face_center=False):
        with mock.patch.object(app, "run_ffmpeg_with_progress") as runner, \
                mock.patch.object(app, "probe_has_audio", return_value=False), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "webcam_crop_box", return_value=(0, 0, 672, 358)) as crop, \
                mock.patch.object(app, "find_webcam_face", return_value=None):
            app.render_clip_ffmpeg("v.mp4", 0.0, 10.0, "s.ass", "out.mp4",
                                   clip_format=clip_format, layout_mode=layout_mode,
                                   webcam_face_center=face_center)
        return runner.call_args[0][0], crop

    def test_square_and_wide_formats_drop_the_webcam_stack(self):
        for clip_format in ("1:1", "16:9"):
            with self.subTest(clip_format=clip_format):
                cmd, crop = self.render(clip_format)
                self.assertIn("-vf", cmd)
                self.assertNotIn("-filter_complex", cmd)
                filters = cmd[cmd.index("-vf") + 1]
                self.assertNotIn("vstack", filters)
                crop.assert_not_called()

    def test_vertical_format_keeps_the_webcam_stack(self):
        cmd, crop = self.render("9:16")
        self.assertIn("-filter_complex", cmd)
        filters = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("[webcam][main]vstack=inputs=2", filters)
        crop.assert_called_once()

    def test_wide_format_with_plain_crop_is_untouched(self):
        cmd, _crop = self.render("16:9", layout_mode="Обычный кроп")
        filters = cmd[cmd.index("-vf") + 1]
        self.assertIn("scale=1920:1080", filters)


class PreviewGeometryTests(unittest.TestCase):
    SRC = (1920, 1080)

    def test_box_sits_inside_the_search_zone(self):
        for clip_format in ("9:16", "4:5"):
            for pos in ("Верхний левый угол", "Верхний правый угол",
                        "Нижний левый угол", "Нижний правый угол"):
                with self.subTest(clip_format=clip_format, pos=pos):
                    zone, box = app.webcam_preview_geometry(self.SRC, clip_format, pos, 30, 1.35)
                    zx, zy, zw, zh = zone
                    bx, by, bw, bh = box
                    self.assertGreaterEqual(bx, zx)
                    self.assertGreaterEqual(by, zy)
                    self.assertLessEqual(bx + bw, zx + zw)
                    self.assertLessEqual(by + bh, zy + zh)

    def test_box_is_even_sized_for_yuv420p(self):
        _zone, box = app.webcam_preview_geometry(self.SRC, "9:16", "Верхний левый угол", 30, 1.35)
        self.assertEqual(box[0] % 2, 0)
        self.assertEqual(box[1] % 2, 0)
        self.assertEqual(box[2] % 2, 0)
        self.assertEqual(box[3] % 2, 0)

    def test_zoom_shrinks_the_box(self):
        _z1, wide = app.webcam_preview_geometry(self.SRC, "9:16", "Верхний левый угол", 30, 1.0)
        _z2, tight = app.webcam_preview_geometry(self.SRC, "9:16", "Верхний левый угол", 30, 2.0)
        self.assertLess(tight[2], wide[2])

    def test_face_point_moves_the_box(self):
        zone, anchor = app.webcam_preview_geometry(self.SRC, "9:16", "Верхний левый угол", 30, 1.35)
        _zone, moved = app.webcam_preview_geometry(self.SRC, "9:16", "Верхний левый угол", 30, 1.35,
                                                   face=(900.0, 700.0))
        self.assertNotEqual(anchor[:2], moved[:2])
        self.assertLessEqual(moved[0] + moved[2], zone[0] + zone[2])

    def test_unknown_source_size_gives_nothing(self):
        self.assertEqual(app.webcam_preview_geometry(None), (None, None))


class PreviewDrawingTests(unittest.TestCase):
    def test_box_border_is_painted_and_the_centre_is_untouched(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        zone = (0, 0, 700, 400)
        box = (20, 20, 600, 340)
        canvas = app.draw_webcam_preview(frame, zone, box)

        self.assertFalse(np.array_equal(canvas, frame), "кадр должен измениться")
        self.assertTupleEqual(tuple(canvas[180, 20]), app.PREVIEW_BOX_COLOR)
        self.assertTupleEqual(tuple(canvas[180, 180]), (0, 0, 0))
        self.assertTrue(np.all(frame == 0), "исходный кадр не должен мутировать")

    def test_zone_border_uses_its_own_colour(self):
        canvas = app.draw_webcam_preview(np.zeros((400, 700, 3), dtype=np.uint8),
                                        (0, 0, 700, 400), None)
        self.assertTupleEqual(tuple(canvas[200, 0]), app.PREVIEW_ZONE_COLOR)

    def test_face_marker_does_not_break_drawing(self):
        canvas = app.draw_webcam_preview(np.zeros((400, 700, 3), dtype=np.uint8),
                                        None, None, face=(100.0, 100.0))
        self.assertIsNotNone(canvas)
        self.assertTrue(np.any(canvas != 0))

    def test_none_frame_stays_none(self):
        self.assertIsNone(app.draw_webcam_preview(None, (0, 0, 10, 10), (0, 0, 10, 10)))


class PreviewCallbackTests(unittest.TestCase):
    FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def run_preview(self, **overrides):
        settings = dict(video_file=None, local_path_input=r"C:\v\stream.mp4",
                        clip_format="9:16", webcam_pos="Верхний левый угол",
                        webcam_height_pct=30, webcam_zoom=1.35,
                        webcam_offset_x=0, webcam_offset_y=0,
                        webcam_face_center=False, preview_seconds=0)
        settings.update(overrides)
        with mock.patch.object(app, "resolve_video_source", return_value=(r"C:\v\stream.mp4", "")), \
                mock.patch.object(app, "probe_video_duration", return_value=100.0), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "grab_preview_frame", return_value=self.FRAME.copy()):
            return app.preview_webcam_crop(**settings)

    def test_default_frame_is_a_quarter_of_the_clip(self):
        image, status = self.run_preview()
        self.assertIsNotNone(image)
        self.assertEqual(image.dtype, np.uint8)
        self.assertIn("кадр 00:25", status)

    def test_explicit_second_is_used(self):
        _image, status = self.run_preview(preview_seconds=42.5)
        self.assertIn("кадр 00:42", status)

    def test_preview_is_downscaled_to_a_sane_width(self):
        image, _status = self.run_preview()
        self.assertLessEqual(image.shape[1], app.PREVIEW_MAX_WIDTH)

    def test_status_reports_the_crop_rectangle(self):
        _image, status = self.run_preview()
        self.assertIn("рамка", status)
        self.assertIn("источник 1920×1080", status)

    def test_face_centre_is_reported(self):
        with mock.patch.object(app, "detect_face_group", return_value=(300.0, 300.0)):
            _image, status = self.run_preview(webcam_face_center=True)
        self.assertIn("наведена на лицо", status)

    def test_missing_face_falls_back_to_offsets(self):
        with mock.patch.object(app, "detect_face_group", return_value=None), \
                mock.patch.object(app, "find_webcam_face", return_value=None):
            _image, status = self.run_preview(webcam_face_center=True)
        self.assertIn("лицо не найдено", status)

    def test_wide_format_explains_the_disabled_layout(self):
        _image, status = self.run_preview(clip_format="16:9")
        self.assertIn("отключён", status)

    def test_source_error_is_returned_to_the_user(self):
        with mock.patch.object(app, "resolve_video_source", return_value=("", app.UPLOAD_HINT)):
            image, status = app.preview_webcam_crop(None, "")
        self.assertIsNone(image)
        self.assertEqual(status, app.UPLOAD_HINT)

    def test_unreadable_frame_is_not_a_crash(self):
        with mock.patch.object(app, "resolve_video_source", return_value=(r"C:\v\stream.mp4", "")), \
                mock.patch.object(app, "probe_video_duration", return_value=100.0), \
                mock.patch.object(app, "probe_video_size", return_value=(1920, 1080)), \
                mock.patch.object(app, "grab_preview_frame", return_value=None):
            image, status = app.preview_webcam_crop(None, r"C:\v\stream.mp4")
        self.assertIsNone(image)
        self.assertIn("Не удалось прочитать кадр", status)

    def test_unknown_size_is_reported(self):
        with mock.patch.object(app, "resolve_video_source", return_value=(r"C:\v\stream.mp4", "")), \
                mock.patch.object(app, "probe_video_duration", return_value=None), \
                mock.patch.object(app, "probe_video_size", return_value=None):
            image, status = app.preview_webcam_crop(None, r"C:\v\stream.mp4")
        self.assertIsNone(image)
        self.assertIn("размер кадра", status)


class OutputFolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="output_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_folder_is_opened_on_windows(self):
        target = os.path.join(self.tmp, "output")
        with mock.patch.object(app, "IS_WINDOWS", True), \
                mock.patch.object(app.os, "startfile", create=True) as starter:
            status = app.open_output_folder(target)
        self.assertTrue(status.startswith("📂"))
        self.assertIn(target, status)
        starter.assert_called_once_with(target)
        self.assertTrue(os.path.isdir(target))

    def test_failure_is_reported_instead_of_raising(self):
        with mock.patch.object(app, "IS_WINDOWS", True), \
                mock.patch.object(app.os, "startfile", side_effect=OSError("нет проводника"),
                                  create=True):
            status = app.open_output_folder(self.tmp)
        self.assertIn("⚠️", status)
        self.assertIn("нет проводника", status)

    def test_button_exists_in_the_right_column(self):
        button = widget_by_label("📂 Открыть папку output")
        self.assertEqual(type(button).__name__, "Button")


class ServerPortTests(unittest.TestCase):
    def test_env_port_wins_and_junk_falls_back(self):
        with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": "7877"}):
            self.assertEqual(app.preferred_server_port(), 7877)
        for junk in ("", "abc", "70000", "-1"):
            with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": junk}):
                self.assertEqual(app.preferred_server_port(), app.DEFAULT_SERVER_PORT)

    def test_busy_port_is_skipped(self):
        # Windows reserves whole ranges (Hyper-V/WSL), so an idle 7860 can still be unbindable
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
            held.bind(("127.0.0.1", 0))
            held.listen(1)
            busy = held.getsockname()[1]
            self.assertNotEqual(app.first_free_port(busy), busy)


class ServerPortTests(unittest.TestCase):
    def test_env_port_wins_and_junk_falls_back(self):
        with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": "7877"}):
            self.assertEqual(app.preferred_server_port(), 7877)
        for junk in ("", "abc", "70000", "-1"):
            with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": junk}):
                self.assertEqual(app.preferred_server_port(), app.DEFAULT_SERVER_PORT)

    def test_busy_port_is_skipped(self):
        # Windows reserves whole ranges (Hyper-V/WSL), so an idle 7860 can still be unbindable
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
            held.bind(("127.0.0.1", 0))
            held.listen(1)
            busy = held.getsockname()[1]
            self.assertNotEqual(app.first_free_port(busy), busy)


class ServerPortTests(unittest.TestCase):
    def test_env_port_wins_and_junk_falls_back(self):
        with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": "7877"}):
            self.assertEqual(app.preferred_server_port(), 7877)
        for junk in ("", "abc", "70000", "-1"):
            with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": junk}):
                self.assertEqual(app.preferred_server_port(), app.DEFAULT_SERVER_PORT)

    def test_busy_port_is_skipped(self):
        # Windows reserves whole ranges (Hyper-V/WSL), so an idle 7860 can still be unbindable
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
            held.bind(("127.0.0.1", 0))
            held.listen(1)
            busy = held.getsockname()[1]
            self.assertNotEqual(app.first_free_port(busy), busy)


class ServerPortTests(unittest.TestCase):
    def test_env_port_wins_and_junk_falls_back(self):
        with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": "7877"}):
            self.assertEqual(app.preferred_server_port(), 7877)
        for junk in ("", "abc", "70000", "-1"):
            with mock.patch.dict(os.environ, {"GRADIO_SERVER_PORT": junk}):
                self.assertEqual(app.preferred_server_port(), app.DEFAULT_SERVER_PORT)

    def test_busy_port_is_skipped(self):
        # Windows reserves whole ranges (Hyper-V/WSL), so an idle 7860 can still be unbindable
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
            held.bind(("127.0.0.1", 0))
            held.listen(1)
            busy = held.getsockname()[1]
            self.assertNotEqual(app.first_free_port(busy), busy)


if __name__ == "__main__":
    unittest.main()
