"""Package D: cached preview, safe presets/history, independent status and stable players."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

import app
from moments import output_history


def labels():
    return {getattr(block, "label", None): block for block in app.demo.blocks.values()}


def mp4(path, size=4):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"x" * size)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.video = os.path.join(self.temp, "source.mp4")
        mp4(self.video)
        self.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.frame[:, :960] = (40, 80, 120)

    def load(self, cache=None, second=0, force=False):
        with mock.patch.object(app, "probe_video_duration", return_value=100.), \
                mock.patch.object(app, "grab_preview_frame", return_value=self.frame) as grab:
            result = app.load_preview_still(None, self.video, second, cache, force)
        return result, grab

    def test_many_geometry_changes_decode_once(self):
        (cache, error), grab = self.load()
        self.assertEqual(error, "")
        self.assertLessEqual(cache["frame"].shape[1], app.PREVIEW_MAX_WIDTH)
        with mock.patch.object(app, "grab_preview_frame", side_effect=AssertionError("decoded")), \
                mock.patch.object(app, "probe_video_duration", side_effect=AssertionError("probed")):
            for zoom in (1., 1.5, 2.2):
                for layout in ("Обычный кроп", "Вебка сверху"):
                    image, composition, status, same = app.redraw_preview(
                        cache, "9:16", layout, "Центр", "Верхний левый угол", 30, zoom)
                    self.assertIs(same, cache)
                    self.assertEqual(composition.shape[:2], (480, 270))
                    self.assertIn("статическая схема", status)
        self.assertEqual(grab.call_count, 1)

    def test_unchanged_reuses_but_time_and_file_changes_decode(self):
        (cache, _), grab = self.load()
        (same, _), second = self.load(cache)
        self.assertIs(same, cache)
        second.assert_not_called()
        (_, _), grab = self.load(cache, second=20)
        grab.assert_called_once()
        mp4(self.video, 8)
        (_, _), grab = self.load(cache)
        grab.assert_called_once()

    def test_invalid_time_is_rejected_before_decoding(self):
        for value in (-1, float("inf"), float("nan")):
            (cache, error), grab = self.load(second=value)
            self.assertIsNone(cache)
            self.assertIn("конечным", error)
            grab.assert_not_called()

    def test_webcam_layout_has_scaled_seam_and_wide_formats_skip_it(self):
        (cache, _), _ = self.load()
        _, image, status, _ = app.redraw_preview(cache, "9:16", "Вебка сверху", webcam_height_pct=30)
        seam = round(480 * app.webcam_block_height(1920, 30) / 1920)
        self.assertEqual(tuple(image[seam, 135]), (15, 23, 42))
        self.assertIn("вебка сверху", status)
        for clip_format in ("1:1", "16:9"):
            _, _, status, _ = app.redraw_preview(cache, clip_format, "Вебка сверху")
            self.assertIn("отключена", status)

    def test_face_center_uses_still_and_caches_detection(self):
        (cache, _), _ = self.load()
        with mock.patch.object(app, "_preview_face", wraps=app._preview_face) as finder, \
                mock.patch.object(app, "_load_cv2", return_value=None), \
                mock.patch.object(app, "face_detection_available", return_value=False):
            app.redraw_preview(cache, "9:16", "Вебка сверху", webcam_face_center=True)
            app.redraw_preview(cache, "9:16", "Вебка сверху", webcam_face_center=True)
        self.assertEqual(finder.call_count, 2)
        self.assertEqual(len(cache["faces"]), 1)

    def test_missing_face_with_detector_mirrors_render_fallback(self):
        (cache, _), _ = self.load()
        with mock.patch.object(app, "_preview_face", return_value=None), \
                mock.patch.object(app, "face_detection_available", return_value=True):
            _, _, status, _ = app.redraw_preview(cache, "9:16", "Вебка сверху", webcam_face_center=True)
        self.assertIn("отключена", status)

    def test_legacy_preview_contract_still_exists(self):
        self.assertTrue(callable(app.preview_webcam_crop))
        widget = labels()["Предпросмотр итоговой композиции"]
        self.assertFalse(widget.interactive)


class PresetTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(app, "PRESETS_FILE", os.path.join(self.temp, "presets.json")))
        self.values = [app.PRESET_FALLBACKS[field] for field in app.PRESET_FIELDS]

    def test_strict_values_are_validated(self):
        values = app._normalise_preset(dict(
            clip_format="2:1", webcam_zoom=float("inf"), webcam_offset_x=1000,
            webcam_face_center="false", subtitle_style="unknown", margin_v=-1,
            content_profile="script"))
        self.assertEqual(values["clip_format"], "9:16")
        self.assertEqual(values["webcam_zoom"], 1.35)
        self.assertEqual(values["webcam_offset_x"], 100)
        self.assertIs(values["webcam_face_center"], False)
        self.assertEqual(values["subtitle_style"], app.DEFAULT_SUBTITLE_STYLE)
        self.assertEqual(values["margin_v"], 0)
        self.assertEqual(values["content_profile"], "game")

    def test_profile_roundtrip_overwrite_confirmation_and_no_credentials(self):
        label = app.PROFILES["podcast"]["label"]
        _, status, confirm = app.ui_save_full_preset("Подкаст", False, label, *self.values)
        self.assertIn("сохранён", status)
        self.assertFalse(confirm)
        _, status, _ = app.ui_save_full_preset("Подкаст", False, app.PROFILES["game"]["label"], *self.values)
        self.assertIn("Подтвердите", status)
        self.assertEqual(app.load_presets()["Подкаст"]["content_profile"], "podcast")
        result = app.ui_apply_full_preset("Подкаст")
        self.assertEqual(result[-2], label)
        with open(app.PRESETS_FILE, encoding="utf-8") as handle:
            stored = handle.read().lower()
        self.assertNotIn("api", stored)
        self.assertNotIn("key", stored)

    def test_old_preset_without_profile_uses_default(self):
        app.save_preset("old", dict(app.PRESET_FALLBACKS))
        self.assertEqual(app.ui_apply_full_preset("old")[-2], app.PROFILES["game"]["label"])

    def test_delete_requires_confirmation_and_builtins_are_valid(self):
        app.save_preset("x", dict(app.PRESET_FALLBACKS))
        self.assertIn("Подтвердите", app.ui_delete_full_preset("x", False)[1])
        self.assertIn("x", app.load_presets())
        self.assertIn("удалён", app.ui_delete_full_preset("x", True)[1])
        for name in app.BUILTIN_LAYOUTS:
            result = app.ui_apply_builtin(name)
            self.assertEqual(len(result), len(app.PRESET_FIELDS) + 2)
            self.assertIn(result[-2], app.CONTENT_PROFILE_LABELS)


class FeedAndHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = os.path.join(self.temp, "output")
        self.enterContext(mock.patch.object(app, "CURRENT_DIR", self.temp))

    def test_legacy_retention_layout_labels_still_load(self):
        preset = app._normalise_preset({"layout_mode": "Кадр + залипалка (кольца)"})
        self.assertEqual(preset["layout_mode"], app.LAYOUT_RETENTION_RINGS)
        preset = app._normalise_preset({"layout_mode": "Вебка + залипалка (кольца)"})
        self.assertEqual(preset["layout_mode"], app.LAYOUT_WEBCAM_RETENTION_RINGS)

    def test_feed_is_split_from_status_and_heartbeat_skips_cards(self):
        clip = dict(path=os.path.join(self.root, "a b.mp4"), score=80, index=1, duration=40, title="<x>")
        payload = app.create_clips_feed_html([clip], status="ok <script>bad</script><br>next")
        status, feed = app.split_pipeline_payload(payload)
        self.assertIn("&lt;script&gt;", status)
        self.assertIn("<br>", status)
        self.assertIn('data-clip-id="', feed)
        self.assertIn('preload="none"', feed)
        self.assertNotIn("?t=", feed)
        self.assertEqual(feed, app.split_pipeline_payload(payload)[1])
        heartbeat, skipped = app.split_pipeline_payload("<div>Шаг 2/4</div>")
        self.assertIn("Шаг", heartbeat)
        self.assertEqual(skipped["__type__"], "update")

    def test_manifest_roundtrip_has_whitelisted_metadata(self):
        path = os.path.join(self.root, "clip.mp4")
        mp4(path)
        output_history.save_run(self.root, "20260101_000000_deadbeef", r"C:\private\stream.mp4",
                                [dict(path=path, score=91, start=1., end=41., duration=40., index=1,
                                      title="Т", format="9:16", mode="llm", profile="game", api_key="secret")])
        record = output_history.inventory(self.root)[0]
        self.assertEqual(record["source"], "stream.mp4")
        self.assertEqual(record["score"], 91)
        with open(os.path.join(self.root, ".history", "20260101_000000_deadbeef.json"), encoding="utf-8") as handle:
            text = handle.read()
        self.assertNotIn("secret", text)
        self.assertNotIn("private", text)
        self.assertTrue(json.loads(text)["clips"][0]["file"] == "clip.mp4")

    def test_inventory_rejects_traversal_partial_empty_and_corrupt_records(self):
        mp4(os.path.join(self.root, "legacy.mp4"))
        mp4(os.path.join(self.root, ".hidden.mp4"))
        mp4(os.path.join(self.root, "x.partial.mp4"))
        mp4(os.path.join(self.root, "empty.mp4"), 0)
        outside = os.path.join(self.temp, "outside.mp4")
        mp4(outside)
        os.makedirs(os.path.join(self.root, ".history"))
        with open(os.path.join(self.root, ".history", "bad.json"), "w", encoding="utf-8") as handle:
            json.dump(dict(version=1, clips=[dict(file="../outside.mp4"), dict(file="x.partial.mp4")]), handle)
        with open(os.path.join(self.root, ".history", "broken.json"), "w", encoding="utf-8") as handle:
            handle.write("{")
        records = output_history.inventory(self.root)
        self.assertEqual([(r["relative"], r["run"]) for r in records], [("legacy.mp4", "legacy")])
        self.assertIsNone(output_history.output_clip(self.root, os.path.abspath(outside)))
        self.assertIsNone(output_history.output_clip(self.root, "../outside.mp4"))

    def test_symlink_is_not_listed_or_deleted_when_supported(self):
        target = os.path.join(self.temp, "target.mp4")
        link = os.path.join(self.root, "link.mp4")
        mp4(target)
        os.makedirs(self.root)
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.assertEqual(output_history.inventory(self.root), [])
        self.assertIn("недопустим", output_history.delete_clip(self.root, "link.mp4", True))
        self.assertTrue(os.path.exists(target))

    def test_delete_requires_confirmation_and_ui_refreshes(self):
        path = os.path.join(self.root, "clip.mp4")
        mp4(path)
        result = app.delete_history_clip("clip.mp4", False)
        self.assertIn("Подтвердите", result[0])
        self.assertTrue(os.path.exists(path))
        result = app.delete_history_clip("clip.mp4", True)
        self.assertIn("удалён", result[0])
        self.assertFalse(os.path.exists(path))
        self.assertEqual(result[-1]["choices"], [])

    def test_history_selection_returns_only_validated_file(self):
        path = os.path.join(self.root, "clip.mp4")
        mp4(path)
        output_history.save_run(self.root, "20260101_000000_deadbeef", "s.mp4", [dict(path=path, score=80)])
        runs, status = app.refresh_output_history()
        self.assertIn("1", status)
        run = runs["value"]
        clips = app.history_clip_choices(run)["choices"]
        self.assertEqual(clips[0][1], "clip.mp4")
        html, files = app.show_history_clip("clip.mp4")
        self.assertEqual(files, [path])
        self.assertIn("Источник: s.mp4", html)
        self.assertEqual(app.show_history_clip("../x.mp4")[1], [])


class WiringTests(unittest.TestCase):
    def test_process_inputs_cover_the_signature_and_output_goes_to_splitter(self):
        functions = list(app.demo.fns.values())
        process = next(fn for fn in functions if fn.fn is app.process_video)
        splitter = next(fn for fn in functions if fn.fn is app.split_pipeline_payload)
        self.assertEqual(len(process.inputs), 35)
        self.assertEqual(len(process.outputs), 2)
        self.assertIs(process.outputs[0], splitter.inputs[0])
        self.assertEqual(len(splitter.outputs), 2)

    def test_geometry_redraws_are_coalesced_and_share_preview_queue(self):
        redraw = next(fn for fn in app.demo.fns.values() if fn.fn is app.redraw_preview)
        refresh = [fn for fn in app.demo.fns.values() if fn.fn is app.refresh_preview]
        self.assertEqual(redraw.trigger_mode, "always_last")
        self.assertEqual({fn.concurrency_id for fn in refresh + [redraw]}, {"still-preview"})

    def test_existing_three_tabs_and_labels_survive(self):
        tabs = [block.label for block in app.demo.blocks.values() if type(block).__name__ == "Tab"]
        self.assertEqual(tabs, ["⚡ Источник и нарезка", "🎨 Кадр, залипалка и мидролл",
                               "💬 Субтитры и Telegram", "🤖 Нейросеть и 🚜 Ферма"])
        for label in ("Предпросмотр рамки вебки", "Пресет настроек", "Имя пресета"):
            self.assertIn(label, labels())

    def test_feed_js_reconciler(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js unavailable")
        script = os.path.join(os.path.dirname(__file__), "js", "clip_feed_test.js")
        result = subprocess.run([node, script], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_feed_url_is_served_from_allowed_output_path(self):
        from fastapi.testclient import TestClient
        temp = self.enterContext(tempfile.TemporaryDirectory())
        root = os.path.join(temp, "output")
        path = os.path.join(root, "clip one.mp4")
        mp4(path, 7)
        mp4(os.path.join(temp, "outside.mp4"), 3)
        # Isolated Blocks: the same file route and allowed_paths as the app, no shared state.
        with app.gr.Blocks() as isolated:
            app.gr.HTML("route check")
        kwargs = dict(server_name="127.0.0.1", server_port=app.first_free_port(7930),
                      allowed_paths=[root], prevent_thread_lock=True, quiet=True)
        isolated.queue().launch(**kwargs)
        try:
            with TestClient(isolated.app) as client:
                response = client.get(app._clip_file_url(path))
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, b"xxxxxxx")
                denied = client.get(app._clip_file_url(os.path.join(temp, "outside.mp4")))
                self.assertNotEqual(denied.status_code, 200)
        finally:
            isolated.close()


if __name__ == "__main__":
    unittest.main()
