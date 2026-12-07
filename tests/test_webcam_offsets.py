"""The webcam X/Y sliders sweep the crop over the whole source frame."""

import unittest

import app

SRC = (1920, 1080)
TARGET_W, WEBCAM_H = 1080, 576          # 9:16 canvas, 30 % webcam block


def crop(corner="Верхний левый угол", **kwargs):
    kwargs.setdefault("zoom", 1.35)
    return app.webcam_crop_box(SRC, corner, TARGET_W, WEBCAM_H, **kwargs)


class WholeFrameSweepTests(unittest.TestCase):
    def test_corner_sliders_reach_both_edges_of_the_frame(self):
        x0, y0, w, h = crop(offset_x=0, offset_y=0)
        self.assertEqual((x0, y0), (0, 0))
        x1, y1, _w, _h = crop(offset_x=100, offset_y=100)
        self.assertEqual((x1, y1), (SRC[0] - w, SRC[1] - h))
        # 50 % sits in the middle of the travel range
        xm, ym, _w2, _h2 = crop(offset_x=50, offset_y=50)
        self.assertLessEqual(abs(xm - (SRC[0] - w) / 2.0), 2)
        self.assertLessEqual(abs(ym - (SRC[1] - h) / 2.0), 2)

    def test_right_and_bottom_corners_sweep_backward(self):
        x0, y0, w, h = crop("Нижний правый угол", offset_x=0, offset_y=0)
        self.assertEqual(x0, SRC[0] - w)
        # the legacy default may sit one pixel inside the frame due to int rounding
        self.assertLessEqual(abs(y0 - (SRC[1] - h)), 2)
        x1, y1, _w, _h = crop("Нижний правый угол", offset_x=100, offset_y=100)
        self.assertEqual((x1, y1), (0, 0))

    def test_the_box_never_leaves_the_picture(self):
        for corner in ("Верхний левый угол", "Верхний правый угол",
                       "Нижний левый угол", "Нижний правый угол",
                       "По центру слева", "По центру справа"):
            for offset_x in (-50, 0, 25, 50, 75, 100, 250):
                for offset_y in (-50, 0, 33, 66, 100, 250):
                    with self.subTest(corner=corner, offset_x=offset_x, offset_y=offset_y):
                        x, y, w, h = crop(corner, offset_x=offset_x, offset_y=offset_y)
                        self.assertGreaterEqual(x, 0)
                        self.assertGreaterEqual(y, 0)
                        self.assertLessEqual(x + w, SRC[0])
                        self.assertLessEqual(y + h, SRC[1])
                        self.assertEqual((x % 2, y % 2, w % 2, h % 2), (0, 0, 0, 0))

    def test_side_positions_keep_their_centred_default(self):
        left = crop("По центру слева")
        right = crop("По центру справа")
        _zone_x, zone_y, _zone_w, zone_h = app.webcam_base_box(
            SRC, "По центру слева", TARGET_W, WEBCAM_H)
        self.assertEqual(left[0], 0)                 # still hugging its own edge
        self.assertEqual(right[0], SRC[0] - right[2])
        self.assertNotEqual(left[1], 0)              # and still vertically centred
        self.assertEqual(left[1], zone_y - zone_y % 2)   # even pixel row
        self.assertLessEqual(left[1] + left[3], zone_y + zone_h)
        # the Y slider still travels all the way to the bottom of the frame
        _x, bottom, _w, _h = crop("По центру слева", offset_y=100)
        self.assertEqual(bottom, SRC[1] - left[3])


class FaceOffsetTests(unittest.TestCase):
    def test_face_anchor_stays_in_zone_and_offsets_nudge_outward(self):
        zone_x, zone_y, zone_w, zone_h = app.webcam_base_box(
            SRC, "Верхний левый угол", TARGET_W, WEBCAM_H)
        x0, y0, w, h = crop(face=(300.0, 200.0))
        self.assertGreaterEqual(x0, zone_x)
        self.assertGreaterEqual(y0, zone_y)
        self.assertLessEqual(x0 + w, zone_x + zone_w)
        self.assertLessEqual(y0 + h, zone_y + zone_h)
        # dragging X to 100 % moves the window to the far right of the whole frame
        x1, _y1, _w1, _h1 = crop(face=(300.0, 200.0), offset_x=100)
        self.assertGreater(x1, x0)
        self.assertEqual(x1, SRC[0] - w)
        # dragging Y to 100 % moves it to the bottom edge
        _x2, y2, _w2, _h2 = crop(face=(300.0, 200.0), offset_y=100)
        self.assertGreater(y2, y0)
        self.assertEqual(y2, SRC[1] - h)


if __name__ == "__main__":
    unittest.main()
