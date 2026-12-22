"""Partner midroll insertion: split point, geometry and integration wiring."""

import os
import subprocess
import tempfile
import unittest
from unittest import mock

import app
from moments import midroll


class SplitTimeTests(unittest.TestCase):
    def test_short_clips_split_at_half(self):
        self.assertEqual(midroll.midroll_split_time(20.0), 10.0)
        self.assertEqual(midroll.midroll_split_time(40.0), 20.0)
        self.assertEqual(midroll.midroll_split_time(60.0), 30.0)

    def test_long_clips_never_split_later_than_38_seconds(self):
        self.assertEqual(midroll.midroll_split_time(76.0), 38.0)
        self.assertEqual(midroll.midroll_split_time(120.0), 38.0)
        self.assertEqual(midroll.midroll_split_time(300.0), 38.0)
        self.assertLessEqual(midroll.midroll_split_time(90.0), 38.0)

    def test_invalid_durations_are_safe(self):
        self.assertEqual(midroll.midroll_split_time(None), 0.0)
        self.assertEqual(midroll.midroll_split_time(-5), 0.0)


class MidrollFilterTests(unittest.TestCase):
    def test_midroll_keeps_aspect_without_stretching_and_fills_85_percent(self):
        graph = midroll.build_midroll_filter(1080, 1920, 40.0)
        self.assertIn("force_original_aspect_ratio=decrease", graph)
        self.assertNotIn("force_original_aspect_ratio=increase", graph)
        # width is never narrower than 85 % of the canvas
        min_w = midroll.midroll_min_width(1080)
        self.assertGreaterEqual(min_w, 0.85 * 1080)
        self.assertLessEqual(min_w, 1080)
        self.assertIn("max(iw,%d)" % min_w, graph)
        # centred on a black canvas
        self.assertIn("pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black", graph)

    def test_filter_puts_main_clip_on_pause_and_plays_full_midroll_between_halves(self):
        graph = midroll.build_midroll_filter(1080, 1920, 80.0)
        self.assertIn("trim=start=0:end=38.000", graph)          # first half
        self.assertIn("trim=start=38.000", graph)                # second half
        self.assertIn("[1:v]scale=", graph)                      # full integration
        self.assertIn("[1:a]aresample=48000", graph)
        self.assertIn(midroll.MIDROLL_LOUDNORM, graph)
        self.assertIn("channel_layouts=stereo", graph)
        self.assertIn("[va][aa][vm][am][vb][ab]concat=n=3:v=1:a=1[vout][aout]", graph)
        # native midroll audio is not muted or cut to a short window
        self.assertIn("setpts=PTS-STARTPTS[vm]", graph)

    def test_midroll_is_never_accelerated_even_with_uniquify(self):
        graph = midroll.build_midroll_filter(1080, 1920, 40.0)
        self.assertNotIn("setpts=PTS/", graph)
        self.assertNotIn("atempo", graph)
        self.assertNotIn("setpts=0.", graph)
        # the midroll chain keeps normal playback speed
        midroll_chain = next(part for part in graph.split(";") if part.startswith("[1:v]"))
        self.assertIn("setpts=PTS-STARTPTS", midroll_chain)
        self.assertNotIn("/", midroll_chain.split("setpts=PTS-STARTPTS")[1])

    def test_command_has_two_inputs_and_no_stream_loop(self):
        cmd = midroll.build_midroll_command(
            "main.mp4", "ad.mp4", "out.mp4", target_w=1080, target_h=1920,
            clip_duration=40.0, ffmpeg_bin="ffmpeg")
        self.assertEqual(cmd.count("-i"), 2)
        self.assertNotIn("-stream_loop", cmd)
        self.assertEqual(cmd[cmd.index("-i") + 1], "main.mp4")
        self.assertEqual(cmd[cmd.index("-i", cmd.index("-i") + 1) + 1], "ad.mp4")
        self.assertEqual(cmd[-1], "out.mp4")


class InsertMidrollTests(unittest.TestCase):
    def test_insert_returns_total_duration_and_split_point(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        main_path = os.path.join(temp, "main.mp4")
        ad_path = os.path.join(temp, "ad.mp4")
        out_path = os.path.join(temp, "out.mp4")
        for path in (main_path, ad_path):
            with open(path, "wb") as handle:
                handle.write(b"fake")
        captured = {}

        def runner(cmd, duration, progress_cb=None):
            captured["cmd"] = cmd
            captured["duration"] = duration

        info = midroll.insert_midroll(
            main_path, ad_path, out_path, target_w=1080, target_h=1920,
            clip_duration=50.0, midroll_duration=12.0, runner=runner)
        self.assertEqual(captured["duration"], 62.0)
        self.assertEqual(info["split_time"], 25.0)
        self.assertEqual(info["midroll_duration"], 12.0)
        self.assertEqual(info["duration"], 62.0)
        self.assertIn("concat=n=3:v=1:a=1", captured["cmd"][captured["cmd"].index("-filter_complex") + 1])

    def test_missing_files_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            midroll.insert_midroll("nope.mp4", "ad.mp4", "out.mp4", clip_duration=10)

    def test_real_ffmpeg_inserts_midroll_between_the_halves(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        main_path = os.path.join(temp, "main.mp4")
        ad_path = os.path.join(temp, "ad.mp4")
        out_path = os.path.join(temp, "out.mp4")
        for path, width, height, duration, color, freq in (
                (main_path, 180, 320, 2.0, "blue", 440),
                (ad_path, 320, 180, 0.6, "red", 880)):
            subprocess.run([
                app.FFMPEG_BIN, "-y",
                "-f", "lavfi", "-i",
                "color=c=%s:s=%dx%d:d=%.2f:r=15" % (color, width, height, duration),
                "-f", "lavfi", "-i",
                "sine=frequency=%d:sample_rate=48000:duration=%.2f" % (freq, duration),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ac", "2", "-shortest", path,
            ], check=True, capture_output=True, timeout=120)
        info = midroll.insert_midroll(
            main_path, ad_path, out_path, target_w=180, target_h=320,
            clip_duration=2.0, main_has_audio=True, midroll_has_audio=True,
            ffmpeg_bin=app.FFMPEG_BIN)
        self.assertTrue(os.path.isfile(out_path))
        self.assertEqual(app.probe_video_size(out_path), (180, 320))
        self.assertAlmostEqual(info["duration"], 2.6, delta=0.05)
        self.assertAlmostEqual(app.probe_video_duration(out_path), 2.6, delta=0.35)


class PipelineMidrollTests(unittest.TestCase):
    def test_render_prepared_clips_inserts_midroll_after_main_render(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        output = os.path.join(temp, "clip.mp4")
        ad_path = os.path.join(temp, "midroll.mp4")
        with open(ad_path, "wb") as handle:
            handle.write(b"ad")
        events = []

        def fake_render(video_path, start_t, end_t, ass_path, output_mp4, **kwargs):
            events.append(("main", kwargs["uniquify"]))
            with open(output_mp4, "wb") as handle:
                handle.write(b"main")

        def fake_insert(main_path, midroll_path, output_path, **kwargs):
            events.append(("midroll", kwargs.get("clip_duration")))
            self.assertNotIn("uniquify", kwargs)
            with open(output_path, "wb") as handle:
                handle.write(b"with-ad")
            return dict(path=output_path, split_time=10.0, midroll_duration=7.5,
                        duration=27.5)

        clip = dict(id="c1", start=0.0, end=20.0, score=80, title="", text="")
        job = dict(source="src.mp4", working_video="src.mp4", temp_dir=temp,
                   words=[], minimum=0.0, maximum=100.0, clips=[clip],
                   mode="llm", profile="game")
        settings = app._normalise_preset({})
        settings.update(rules={}, profile="game", uniquify=True,
                        midroll_enabled=True, midroll_path=ad_path)
        captured = {}

        def fake_feed(clips, clip_format="9:16", status=""):
            captured["clips"] = [dict(item) for item in clips]
            return ""

        with mock.patch.object(app, "render_clip_ffmpeg", side_effect=fake_render), \
                mock.patch.object(app, "create_ass_subtitles"), \
                mock.patch.object(app, "create_clips_feed_html", side_effect=fake_feed), \
                mock.patch.object(app, "get_unique_output_path", return_value=output), \
                mock.patch.object(app, "probe_video_duration", return_value=7.5), \
                mock.patch.object(app, "probe_has_audio", return_value=True), \
                mock.patch.object(app.midroll_module, "insert_midroll",
                                  side_effect=fake_insert), \
                mock.patch.object(app, "output_history") as history:
            list(app.render_prepared_clips(job, [clip], settings))

        self.assertEqual([name for name, _value in events], ["main", "midroll"])
        self.assertTrue(events[0][1], "uniquify применяется к основному клипу")
        self.assertEqual(events[1][1], 20.0)
        # result duration includes the midroll
        self.assertEqual(captured["clips"][-1]["duration"], 27.5)
        saved = history.save_run.call_args[0][3]
        self.assertEqual(saved[0]["duration"], 27.5)
        with open(output, "rb") as handle:
            self.assertEqual(handle.read(), b"with-ad")


if __name__ == "__main__":
    unittest.main()
