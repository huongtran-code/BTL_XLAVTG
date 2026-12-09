# De13_BTL/tests/test_app.py
# Python 3.12 / unittest + PySide6 (offscreen) / Windows / De13_BTL
"""
Bo kiem thu chuc nang va truong hop bien cho ung dung
"Tinh Histogram va Nang cao Chat luong Anh bang Histogram" (De tai 13).

Chay kiem thu:
    set QT_QPA_PLATFORM=offscreen
    .venv\\Scripts\\python.exe -m unittest discover -s De13_BTL/tests -v
"""

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image as PILImage
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import main as app_mod  # noqa: E402


_QAPP = None


def ensure_qapp():
    global _QAPP
    _QAPP = QApplication.instance()
    if _QAPP is None:
        _QAPP = QApplication(["test_app"])
    return _QAPP


class TestImageLoadingAndInvalidInputs(unittest.TestCase):
    """Nhom 1: Mo anh hop le, duong dan Unicode, va du lieu anh khong hop le."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_tc01_open_valid_sample_png_and_jpg(self):
        sample_png = PROJECT_DIR / "assets" / "sample_test.png"
        sample_jpg = PROJECT_DIR / "assets" / "thiennhien.jpg"
        self.assertTrue(sample_png.exists(), "Thieu assets/sample_test.png")
        self.assertTrue(sample_jpg.exists(), "Thieu assets/thiennhien.jpg")

        img_png = app_mod.read_image_universal(sample_png, grayscale=False)
        img_jpg = app_mod.read_image_universal(sample_jpg, grayscale=False)
        self.assertIsNotNone(img_png)
        self.assertIsNotNone(img_jpg)
        self.assertEqual(img_png.ndim, 3)
        self.assertEqual(img_png.shape[2], 3)
        self.assertEqual(img_png.dtype, np.uint8)
        self.assertEqual(img_jpg.ndim, 3)
        self.assertEqual(img_jpg.shape[2], 3)

    def test_tc02_open_unicode_vietnamese_path(self):
        vn_dir = self.tmp / "thư mục ảnh tiếng việt"
        vn_dir.mkdir(parents=True, exist_ok=True)
        vn_file = vn_dir / "ảnh_kiểm_thử_đề_13.png"
        arr = np.full((40, 60, 3), (30, 120, 210), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        self.assertTrue(ok)
        buf.tofile(str(vn_file))

        loaded = app_mod.read_image_universal(vn_file, grayscale=False)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape, (40, 60, 3))
        self.assertTrue(np.array_equal(loaded, arr))

    def test_tc03_open_pillow_fallback_gif_and_grayscale(self):
        gif_path = self.tmp / "sample.gif"
        pil_img = PILImage.fromarray(
            np.tile(np.arange(0, 256, 4, dtype=np.uint8), (32, 1)), mode="L"
        )
        pil_img.save(gif_path, format="GIF")

        loaded_color = app_mod.read_image_universal(gif_path, grayscale=False)
        loaded_gray = app_mod.read_image_universal(gif_path, grayscale=True)
        self.assertIsNotNone(loaded_color)
        self.assertEqual(loaded_color.shape, (32, 64, 3))
        self.assertIsNotNone(loaded_gray)
        self.assertEqual(loaded_gray.shape, (32, 64))

    def test_tc04_open_nonexistent_file_returns_none(self):
        missing = self.tmp / "khong_ton_tai.png"
        self.assertIsNone(app_mod.read_image_universal(missing))

    def test_tc05_open_empty_zero_byte_file_returns_none(self):
        empty = self.tmp / "empty.png"
        empty.write_bytes(b"")
        self.assertIsNone(app_mod.read_image_universal(empty))

    def test_tc06_open_corrupted_fake_png_returns_none(self):
        corrupt = self.tmp / "corrupt.png"
        corrupt.write_bytes(b"THIS IS NOT A VALID PNG IMAGE FILE 1234567890")
        self.assertIsNone(app_mod.read_image_universal(corrupt))

    def test_tc07_open_directory_path_returns_none(self):
        self.assertIsNone(app_mod.read_image_universal(self.tmp))

    def test_tc08_open_truncated_jpeg_returns_none_or_safe_array(self):
        sample_jpg = PROJECT_DIR / "assets" / "thiennhien.jpg"
        raw = sample_jpg.read_bytes()
        truncated = self.tmp / "truncated.jpg"
        truncated.write_bytes(raw[:40])
        res = app_mod.read_image_universal(truncated)
        # Phai khong crash; voi 40 byte header bi cat ngan, khong the giai ma thanh anh hop le
        self.assertIsNone(res)


class TestCoreAlgorithms(unittest.TestCase):
    """Nhom 2: Kiem thu thuat toan Histogram, Contrast Stretching, HE, CLAHE, Gamma, Otsu."""

    def test_tc09_calculate_histogram_exact_counts(self):
        gray = np.array([[0, 0, 128], [128, 128, 255]], dtype=np.uint8)
        hist = app_mod.calculate_histogram(gray)
        self.assertEqual(hist.shape, (256,))
        self.assertEqual(hist.dtype, np.int64)
        self.assertEqual(int(hist.sum()), gray.size)
        self.assertEqual(int(hist[0]), 2)
        self.assertEqual(int(hist[128]), 3)
        self.assertEqual(int(hist[255]), 1)
        self.assertEqual(int(hist[1]), 0)

    def test_tc10_calculate_histogram_matches_opencv_reference(self):
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 256, size=(120, 160), dtype=np.uint8)
        hist_custom = app_mod.calculate_histogram(gray)
        hist_cv = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.int64)
        self.assertTrue(np.array_equal(hist_custom, hist_cv))

    def test_tc11_contrast_stretch_auto_full_dynamic_range(self):
        gray = np.linspace(50, 150, 100, dtype=np.uint8).reshape(10, 10)
        stretched = app_mod.contrast_stretch(gray)
        self.assertEqual(stretched.dtype, np.uint8)
        self.assertEqual(int(stretched.min()), 0)
        self.assertEqual(int(stretched.max()), 255)
        self.assertGreater(float(stretched.std()), float(gray.std()))

    def test_tc12_contrast_stretch_custom_bounds_clipping(self):
        gray = np.array([[20, 50, 100, 150, 220]], dtype=np.uint8)
        out = app_mod.contrast_stretch(gray, r_min=50, r_max=150, s_min=10, s_max=210)
        self.assertEqual(int(out[0, 0]), 10)   # < r_min -> s_min
        self.assertEqual(int(out[0, 1]), 10)   # == r_min -> s_min
        self.assertEqual(int(out[0, 2]), 110)  # midpoint -> 110
        self.assertEqual(int(out[0, 3]), 210)  # == r_max -> s_max
        self.assertEqual(int(out[0, 4]), 210)  # > r_max -> s_max

    def test_tc13_contrast_stretch_constant_image_edge_case(self):
        const = np.full((30, 30), 120, dtype=np.uint8)
        out = app_mod.contrast_stretch(const)
        self.assertTrue(np.array_equal(out, const))
        self.assertIsNot(out, const)

    def test_tc14_histogram_equalization_expands_low_contrast(self):
        rng = np.random.default_rng(7)
        gray = rng.integers(80, 120, size=(100, 100), dtype=np.uint8)
        eq = app_mod.histogram_equalization(gray)
        self.assertEqual(eq.dtype, np.uint8)
        self.assertEqual(int(eq.min()), 0)
        self.assertEqual(int(eq.max()), 255)
        self.assertGreater(float(eq.std()), float(gray.std()) * 2.0)

    def test_tc15_histogram_equalization_constant_image_edge_case(self):
        const = np.full((25, 25), 0, dtype=np.uint8)
        out = app_mod.histogram_equalization(const)
        self.assertTrue(np.array_equal(out, const))

    def test_tc16_clahe_and_gamma_behavior(self):
        rng = np.random.default_rng(13)
        dark = rng.integers(10, 70, size=(64, 64), dtype=np.uint8)
        out_clahe = app_mod.clahe_enhance(dark, clip_limit=2.0, tile_grid=4)
        self.assertEqual(out_clahe.shape, dark.shape)
        self.assertEqual(out_clahe.dtype, np.uint8)
        self.assertGreater(float(out_clahe.std()), float(dark.std()))

        brighter = app_mod.gamma_correction(dark, gamma=0.5)
        darker = app_mod.gamma_correction(dark, gamma=2.0)
        same = app_mod.gamma_correction(dark, gamma=1.0)
        self.assertGreater(float(brighter.mean()), float(dark.mean()))
        self.assertLess(float(darker.mean()), float(dark.mean()))
        self.assertTrue(np.array_equal(same, dark))

    def test_tc17_clahe_tiny_image_edge_case(self):
        tiny = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        out = app_mod.clahe_enhance(tiny, clip_limit=2.0, tile_grid=8)
        self.assertEqual(out.shape, tiny.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_tc18_color_image_lab_preserves_chroma_channels(self):
        img = app_mod.read_image_universal(PROJECT_DIR / "assets" / "sample_test.png")
        self.assertIsNotNone(img)
        orig_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        for method in (
            "Cân bằng histogram",
            "Kéo giãn tương phản",
            "CLAHE (Cân bằng cục bộ)",
            "Biến đổi Gamma (γ)",
        ):
            out = app_mod.enhance_color_image(img, method)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, np.uint8)
            out_lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            # Kênh A, B không bị lệch màu nặng (sai số nhỏ chỉ do lượng tử hóa 8-bit LAB<->BGR)
            mean_diff_a = float(np.mean(np.abs(orig_lab[:, :, 1].astype(np.int16) - out_lab[:, :, 1].astype(np.int16))))
            mean_diff_b = float(np.mean(np.abs(orig_lab[:, :, 2].astype(np.int16) - out_lab[:, :, 2].astype(np.int16))))
            self.assertLess(mean_diff_a, 8.0, f"Kenh A lech qua nhieu voi {method}")
            self.assertLess(mean_diff_b, 8.0, f"Kenh B lech qua nhieu voi {method}")

    def test_tc19_otsu_bimodal_matches_opencv_reference(self):
        rng = np.random.default_rng(99)
        bg = np.clip(rng.normal(50, 10, (100, 100)), 0, 255).astype(np.uint8)
        fg = np.clip(rng.normal(200, 10, (100, 100)), 0, 255).astype(np.uint8)
        bimodal = np.hstack([bg, fg])

        t_custom, mask_custom, variance = app_mod.otsu_threshold_full(bimodal)
        t_cv, mask_cv = cv2.threshold(bimodal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        self.assertEqual(variance.shape, (256,))
        self.assertLessEqual(abs(t_custom - int(t_cv)), 1)
        self.assertTrue(np.array_equal(mask_custom, (bimodal > t_custom).astype(np.uint8) * 255))
        # Ngưỡng phải nằm giữa 2 đỉnh [80..170]
        self.assertGreater(t_custom, 80)
        self.assertLess(t_custom, 170)

    def test_tc20_otsu_constant_image_returns_zero_mask_and_flat_level(self):
        # Sau khi sua BUG-04: anh dong nhat (all 128) khong co ranh gioi 2 lop
        # -> tra nguong T=128, mat na toan 0 (0% doi tuong), phuong sai toan 0.0 (khong NaN).
        const128 = np.full((40, 40), 128, dtype=np.uint8)
        t, mask, var = app_mod.otsu_threshold_full(const128)
        self.assertEqual(t, 128)
        self.assertTrue(np.all(var == 0.0))
        self.assertTrue(np.all(np.isfinite(var)))
        self.assertEqual(int(np.count_nonzero(mask)), 0)

    def test_tc37_otsu_all_edge_cases_and_clear_bimodal(self):
        # 1. Anh toan den (all 0)
        black = np.zeros((32, 32), dtype=np.uint8)
        t_b, mask_b, var_b = app_mod.otsu_threshold_full(black)
        self.assertEqual(t_b, 0)
        self.assertEqual(int(np.count_nonzero(mask_b)), 0)
        self.assertTrue(np.all(var_b == 0.0) and np.all(np.isfinite(var_b)))

        # 2. Anh toan trang (all 255)
        white = np.full((32, 32), 255, dtype=np.uint8)
        t_w, mask_w, var_w = app_mod.otsu_threshold_full(white)
        self.assertEqual(t_w, 255)
        self.assertEqual(int(np.count_nonzero(mask_w)), 0)
        self.assertTrue(np.all(var_w == 0.0) and np.all(np.isfinite(var_w)))

        # 3. Anh dong nhat muc xam 128
        mid = np.full((32, 32), 128, dtype=np.uint8)
        t_m, mask_m, var_m = app_mod.otsu_threshold_full(mid)
        self.assertEqual(t_m, 128)
        self.assertEqual(int(np.count_nonzero(mask_m)), 0)
        self.assertTrue(np.all(var_m == 0.0) and np.all(np.isfinite(var_m)))

        # 4. Anh rong (0x0) va None -> raise ValueError, khong chia cho 0 / NaN
        empty = np.array([], dtype=np.uint8).reshape(0, 0)
        with self.assertRaises(ValueError):
            app_mod.otsu_threshold_full(empty)
        with self.assertRaises(ValueError):
            app_mod.otsu_threshold_full(None)

        # 5. Anh 2 vung sang toi ro rang (30 vs 220)
        bimodal = np.full((40, 80), 30, dtype=np.uint8)
        bimodal[:, 40:] = 220
        t_bi, mask_bi, var_bi = app_mod.otsu_threshold_full(bimodal)
        self.assertGreaterEqual(t_bi, 30)
        self.assertLess(t_bi, 220)
        self.assertTrue(np.all(np.isfinite(var_bi)))
        self.assertEqual(int(np.count_nonzero(mask_bi[:, :40])), 0)
        self.assertEqual(int(np.count_nonzero(mask_bi[:, 40:])), 40 * 40)

    def test_tc21_mask_and_pair_quality_metrics(self):
        m1 = np.zeros((10, 10), dtype=np.uint8)
        m2 = np.zeros((10, 10), dtype=np.uint8)
        m1[:, :5] = 255
        m2[:, 2:7] = 255  # inter=30, union=70, diff=40
        metrics = app_mod.compute_mask_metrics(m1, m2)
        self.assertAlmostEqual(metrics["iou"], 30.0 / 70.0 * 100.0, places=4)
        self.assertAlmostEqual(metrics["dice"], 60.0 / 100.0 * 100.0, places=4)
        self.assertAlmostEqual(metrics["diff_rate"], 40.0, places=4)
        self.assertEqual(metrics["common_pixels"], 30)
        self.assertEqual(metrics["added_pixels"], 20)
        self.assertEqual(metrics["removed_pixels"], 20)

        # Pair quality metrics cho 2 anh giong het nhau
        gray = np.tile(np.arange(0, 256, 8, dtype=np.uint8), (32, 1))
        pm = app_mod.compute_pair_quality_metrics(gray, gray)
        self.assertEqual(pm["mse"], 0.0)
        self.assertTrue(np.isinf(pm["psnr"]))
        self.assertAlmostEqual(pm["ssim"], 1.0, places=4)
        self.assertAlmostEqual(pm["ambe"], 0.0, places=4)
        self.assertAlmostEqual(pm["cii"], 1.0, places=4)

    def test_tc22_edge_case_1x1_image_metrics_and_enhancement(self):
        px = np.array([[[100, 120, 140]]], dtype=np.uint8)
        out_he = app_mod.enhance_color_image(px, "Cân bằng histogram")
        out_cs = app_mod.enhance_color_image(px, "Kéo giãn tương phản")
        out_cl = app_mod.enhance_color_image(px, "CLAHE (Cân bằng cục bộ)")
        out_gm = app_mod.enhance_color_image(px, "Biến đổi Gamma (γ)", gamma=0.7)
        for out in (out_he, out_cs, out_cl, out_gm):
            self.assertEqual(out.shape, (1, 1, 3))
        g1 = app_mod.to_gray(px)
        s1 = app_mod.calculate_image_stats(g1)
        self.assertEqual(s1["sharpness"], 0.0)
        self.assertEqual(s1["range"], 0)
        pm = app_mod.compute_pair_quality_metrics(g1, g1, s1=s1, s2=s1)
        self.assertEqual(pm["mse"], 0.0)
        # Sau khi sua BUG-05: voi std1=std2=0, cii nhat quan = 1.0 (khop cache ban dau)
        self.assertEqual(pm["cii"], 1.0)

    def test_tc41_validation_guards_for_hist_metrics_and_masks(self):
        # BUG-06: calculate_histogram chan None & 3-kenh, tra toan 0 cho mang 0x0
        with self.assertRaises(ValueError):
            app_mod.calculate_histogram(None)
        with self.assertRaises(ValueError):
            app_mod.calculate_histogram(np.zeros((10, 10, 3), dtype=np.uint8))
        h_empty = app_mod.calculate_histogram(np.empty((0, 0), dtype=np.uint8))
        self.assertEqual(h_empty.shape, (256,))
        self.assertEqual(int(h_empty.sum()), 0)

        # BUG-06: compute_pair_quality_metrics chan mang rong & lech kich thuoc
        with self.assertRaises(ValueError):
            app_mod.compute_pair_quality_metrics(np.empty((0, 0), dtype=np.uint8), np.empty((0, 0), dtype=np.uint8))
        with self.assertRaises(ValueError):
            app_mod.compute_pair_quality_metrics(np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 12), dtype=np.uint8))

        # BUG-06: compute_mask_metrics chan mang rong & lech kich thuoc (khong ZeroDivisionError)
        with self.assertRaises(ValueError):
            app_mod.compute_mask_metrics(np.empty((0, 0), dtype=np.uint8), np.empty((0, 0), dtype=np.uint8))
        with self.assertRaises(ValueError):
            app_mod.compute_mask_metrics(np.zeros((10, 10), dtype=np.uint8), np.zeros((12, 10), dtype=np.uint8))

    def test_tc23_empty_array_raises_in_contrast_stretch(self):
        empty = np.array([], dtype=np.uint8).reshape(0, 0)
        with self.assertRaises(ValueError):
            app_mod.contrast_stretch(empty)


class TestGUIEndToEndWorkflow(unittest.TestCase):
    """Nhom 3: Kiem thu tich hop giao dien PySide6 (offscreen) cac luong nguoi dung chinh."""

    @classmethod
    def setUpClass(cls):
        ensure_qapp()

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self._orig_logs_dir = app_mod.LOGS_DIR
        app_mod.LOGS_DIR = self.tmp / "logs"
        app_mod.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.win = app_mod.ImageProcessingStudio()

    def tearDown(self):
        self.win.close()
        app_mod.LOGS_DIR = self._orig_logs_dir
        self.tmpdir.cleanup()

    def test_tc24_gui_open_color_image_and_toggle_gray_view(self):
        sample = PROJECT_DIR / "assets" / "sample_test.png"
        self.win.load_image(str(sample))
        self.assertIsNotNone(self.win.original)
        self.assertIsNotNone(self.win.canvas_orig.qimage)
        self.assertEqual(self.win.canvas_orig.qimage.format().name, "Format_RGB888")
        self.assertTrue(self.win.btn_save.isEnabled())
        self.assertTrue(self.win.btn_report.isEnabled())

        # Bat che do xem anh xam
        self.win.chk_gray_orig.setChecked(True)
        self.assertEqual(self.win.canvas_orig.qimage.format().name, "Format_Grayscale8")
        self.win.chk_gray_orig.setChecked(False)
        self.assertEqual(self.win.canvas_orig.qimage.format().name, "Format_RGB888")

    def test_tc25_gui_invalid_image_shows_warning_and_keeps_state(self):
        corrupt = self.tmp / "broken.png"
        corrupt.write_bytes(b"corrupted-binary-content")
        with patch.object(QMessageBox, "warning") as mock_warn:
            self.win.load_image(str(corrupt))
            mock_warn.assert_called_once()
        self.assertIsNone(self.win.original)
        self.assertFalse(self.win.btn_save.isEnabled())

    def test_tc26_gui_all_enhancement_methods_and_comparison_tables(self):
        sample = PROJECT_DIR / "assets" / "thiennhien.jpg"
        self.win.load_image(str(sample))

        for method in self.win.METHODS:
            self.win.combo_method.setCurrentText(method)
            self.win.apply_enhancement()
            self.assertIsNotNone(self.win.processed)
            self.assertEqual(self.win.processed.shape, self.win.original.shape)
            self.assertIsNotNone(self.win.method_used)
            self.assertGreater(self.win.table_key.rowCount(), 5)
            self.assertGreater(self.win.table.rowCount(), 5)
            self.assertEqual(int(self.win._proc_hist.sum()), self.win._proc_gray.size)

        # Dat lai ve trang thai ban dau
        self.win.reset()
        self.assertIsNone(self.win.method_used)
        self.assertTrue(np.array_equal(self.win.processed, self.win.original))

    def test_tc27_gui_otsu_segmentation_view_modes_and_ground_truth(self):
        sample = PROJECT_DIR / "assets" / "sample_test.png"
        self.win.load_image(str(sample))
        self.win.combo_method.setCurrentText("Cân bằng histogram")
        self.win.apply_enhancement()
        self.win.apply_otsu()

        self.assertIsNotNone(self.win.otsu)
        self.assertIsNotNone(self.win.diff_map)
        self.assertEqual(self.win.tabs.currentIndex(), 1)
        self.assertIn("IoU:", self.win.lbl_otsu_summary.text())

        # Kiem tra ca 3 che do hien thi Otsu
        for mode in self.win.VIEW_MODES:
            self.win.combo_view.setCurrentText(mode)
            disp_o = self.win.get_display_image("orig")
            disp_p = self.win.get_display_image("proc")
            self.assertIsNotNone(disp_o)
            self.assertIsNotNone(disp_p)

        # Nap Ground Truth gia lap khac kich thuoc -> tu resize va tinh IoU/Dice vs GT
        gt_path = self.tmp / "gt_mask.png"
        gt_small = np.zeros((50, 50), dtype=np.uint8)
        gt_small[10:40, 10:40] = 255
        cv2.imwrite(str(gt_path), gt_small)
        with patch("main.QFileDialog.getOpenFileName", return_value=(str(gt_path), "")):
            self.win.load_ground_truth()
        self.assertIsNotNone(self.win.gt_mask)
        self.assertEqual(self.win.gt_mask.shape[:2], self.win.original.shape[:2])
        table_texts = [
            self.win.table.item(r, 0).text() for r in range(self.win.table.rowCount())
        ]
        self.assertIn("IoU so với Ground Truth", table_texts)

    def test_tc28_gui_save_results_and_export_report(self):
        sample = PROJECT_DIR / "assets" / "sample_test.png"
        self.win.load_image(str(sample))
        self.win.combo_method.setCurrentText("Kéo giãn tương phản")
        self.win.apply_enhancement()
        self.win.apply_otsu()

        out_dir = self.tmp / "saved_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        with patch("main.QFileDialog.getExistingDirectory", return_value=str(out_dir)), \
             patch.object(QMessageBox, "information") as mock_info:
            self.win.save_results()
            mock_info.assert_called_once()

        expected_files = [
            "01_anh_goc.png",
            "02_anh_sau_nang_cao.png",
            "03_anh_goc_xam.png",
            "04_anh_sau_nang_cao_xam.png",
            "05_otsu_mat_na_goc.png",
            "06_otsu_mat_na_sau_nang_cao.png",
            "07_otsu_bando_sai_khac.png",
            "08_otsu_tach_doi_tuong_goc.png",
            "09_otsu_tach_doi_tuong_sau_nang_cao.png",
        ]
        for fname in expected_files:
            fpath = out_dir / fname
            self.assertTrue(fpath.exists(), f"Thieu tep xuat: {fname}")
            reloaded = app_mod.read_image_universal(fpath)
            self.assertIsNotNone(reloaded)

        report_path = self.tmp / "BaoCao_Test.txt"
        with patch("main.QFileDialog.getSaveFileName", return_value=(str(report_path), "Text Files (*.txt)")), \
             patch.object(QMessageBox, "information") as mock_info:
            self.win.export_report()
            mock_info.assert_called_once()

        self.assertTrue(report_path.exists())
        report_text = report_path.read_text(encoding="utf-8")
        self.assertIn("BÁO CÁO KẾT QUẢ THỰC NGHIỆM - ĐỀ TÀI 13", report_text)
        self.assertIn("IoU (Jaccard Index)", report_text)

    @staticmethod
    def _wait_for_worker(worker, timeout_ms: int = 15000):
        """Chay QEventLoop cho toi khi QThread hoan thanh va giao het signal ve Main UI Thread."""
        if worker is None:
            return
        if worker.isRunning():
            loop = QEventLoop()
            worker.finished.connect(loop.quit)
            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(loop.quit)
            timer.start(timeout_ms)
            loop.exec()
            timer.stop()
        QApplication.processEvents()

    def test_tc29_gui_batch_benchmark_and_csv_export_with_corrupt_file(self):
        batch_dir = self.tmp / "batch_mix"
        batch_dir.mkdir(parents=True, exist_ok=True)
        # 2 anh hop le + 1 anh hong
        rng = np.random.default_rng(1)
        for i in range(2):
            arr = rng.integers(40, 120, size=(60, 80, 3), dtype=np.uint8)
            cv2.imwrite(str(batch_dir / f"img_{i}.png"), arr)
        (batch_dir / "broken.png").write_bytes(b"invalid-bytes")

        with patch("main.QFileDialog.getExistingDirectory", return_value=str(batch_dir)):
            self.win.choose_batch_folder()
        self.win.combo_method.setCurrentText("Cân bằng histogram")
        self.win.run_batch_benchmark()
        self._wait_for_worker(self.win._batch_worker)

        # 2 anh hop le duoc tinh, 1 anh hong bi bo qua khong crash
        self.assertEqual(len(self.win.batch_results), 2)
        self.assertTrue(self.win.btn_export_batch.isEnabled())
        self.assertTrue(self.win.btn_batch_charts.isEnabled())

        csv_path = self.tmp / "batch_out.csv"
        with patch("main.QFileDialog.getSaveFileName", return_value=(str(csv_path), "CSV Files (*.csv)")), \
             patch.object(QMessageBox, "information") as mock_info:
            self.win.export_batch_csv()
            mock_info.assert_called_once()
        self.assertTrue(csv_path.exists())
        lines = csv_path.read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(len(lines), 3)  # header + 2 rows

    def test_tc30_gui_actions_without_image_show_info_safely(self):
        with patch.object(QMessageBox, "information") as mock_info:
            self.win.apply_enhancement()
            self.win.apply_otsu()
            self.win.save_results()
            self.win.export_report()
            self.assertEqual(mock_info.call_count, 4)

    def test_tc31_rgba_png_transparency_handling_white_background(self):
        # Sau khi sua BUG-03: anh PNG RGBA nen trong suot (RGB=(0,0,0), A=0) duoc ghep nen trang [255,255,255]
        # nhat quan giua nhanh OpenCV va nhanh Pillow; vung do dac (A=255) giu nguyen BGR=[0,0,255].
        rgba_path = self.tmp / "transparent_black.png"
        rgba = np.zeros((20, 20, 4), dtype=np.uint8)
        rgba[5:15, 5:15] = [255, 0, 0, 255]  # o vuong do o giua, xung quanh trong suot
        PILImage.fromarray(rgba, mode="RGBA").save(rgba_path)

        loaded = app_mod.read_image_universal(rgba_path, grayscale=False)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape, (20, 20, 3))
        self.assertTrue(np.array_equal(loaded[0, 0], np.array([255, 255, 255], dtype=np.uint8)))
        self.assertTrue(np.array_equal(loaded[10, 10], np.array([0, 0, 255], dtype=np.uint8)))

    def test_tc33_contrast_stretch_validation_and_rmax_eq_rmin(self):
        # Kiem tra bat buoc BUG-01: [20, 50, 100, 150, 220] voi r=[50,150], s=[10,210] -> [10, 10, 110, 210, 210]
        arr = np.array([[20, 50, 100, 150, 220]], dtype=np.uint8)
        out = app_mod.contrast_stretch(arr, r_min=50, r_max=150, s_min=10, s_max=210)
        self.assertEqual(out.tolist(), [[10, 10, 110, 210, 210]])

        # Truong hop r_max == r_min phai tra ban sao nguyen ven, khong chia cho 0
        same_bounds = app_mod.contrast_stretch(arr, r_min=100, r_max=100, s_min=10, s_max=210)
        self.assertTrue(np.array_equal(same_bounds, arr))
        self.assertIsNot(same_bounds, arr)

        # Tham so khong hop le: s_max < s_min hoac NaN/inf -> ValueError
        with self.assertRaises(ValueError):
            app_mod.contrast_stretch(arr, r_min=50, r_max=150, s_min=200, s_max=50)
        with self.assertRaises(ValueError):
            app_mod.contrast_stretch(arr, r_min=float("nan"), r_max=150)

    def test_tc34_rgba_png_opencv_consistent_with_pillow(self):
        # Tao anh PNG RGBA gom 3 vung: trong suot hoan toan (A=0), ban trong suot (A=128), dac (A=255)
        rgba_path = self.tmp / "alpha_levels.png"
        rgba = np.zeros((10, 30, 4), dtype=np.uint8)
        rgba[:, 0:10] = [255, 0, 0, 0]       # trong suot hoan toan -> nen trang (255,255,255)
        rgba[:, 10:20] = [0, 100, 200, 128]  # ban trong suot -> pha tron voi nen trang
        rgba[:, 20:30] = [10, 120, 230, 255] # dac -> giu nguyen mau RGB=(10,120,230) -> BGR=(230,120,10)
        PILImage.fromarray(rgba, mode="RGBA").save(rgba_path)

        # Doc bang nhanh 1 (OpenCV)
        out_cv = app_mod.read_image_universal(rgba_path, grayscale=False)
        # Ep doc bang nhanh 2 (Pillow) bang cach vo hieu hoa cv2.imdecode tam thoi
        with patch.object(app_mod.cv2, "imdecode", return_value=None):
            out_pil = app_mod.read_image_universal(rgba_path, grayscale=False)

        self.assertIsNotNone(out_cv)
        self.assertIsNotNone(out_pil)
        self.assertEqual(out_cv.shape, out_pil.shape)
        self.assertTrue(np.array_equal(out_cv[0, 0], np.array([255, 255, 255], dtype=np.uint8)))
        self.assertTrue(np.array_equal(out_cv[0, 25], np.array([230, 120, 10], dtype=np.uint8)))
        # Nhat quan giua OpenCV va Pillow (chenh lech lam tron <= 1 don vi 8-bit)
        max_diff = int(np.max(np.abs(out_cv.astype(np.int16) - out_pil.astype(np.int16))))
        self.assertLessEqual(max_diff, 1)

    def test_tc35_jpeg_and_rgb_png_unaffected_by_alpha_fix(self):
        jpg_path = PROJECT_DIR / "assets" / "thiennhien.jpg"
        png_path = PROJECT_DIR / "assets" / "sample_test.png"

        for p in (jpg_path, png_path):
            raw = np.fromfile(str(p), dtype=np.uint8)
            expected = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            actual = app_mod.read_image_universal(p, grayscale=False)
            self.assertIsNotNone(actual)
            self.assertTrue(np.array_equal(actual, expected), f"Khac biet tren {p.name}")

    def test_tc36_requirements_contains_pillow_and_optional_heif_note(self):
        req_text = (PROJECT_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertIn("pillow>=", req_text)
        self.assertIn("pillow-heif", req_text)

    def test_tc38_batch_worker_runs_off_main_thread_and_supports_cancel(self):
        batch_dir = self.tmp / "batch_async"
        batch_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(11)
        for i in range(6):
            arr = rng.integers(30, 180, size=(50, 50, 3), dtype=np.uint8)
            cv2.imwrite(str(batch_dir / f"img_{i:02d}.png"), arr)

        main_tid = threading.get_ident()
        worker_tids = []
        orig_eval = app_mod.ImageProcessingStudio._eval_batch_item

        def slow_tracked_eval(args):
            worker_tids.append(threading.get_ident())
            time.sleep(0.05)
            return orig_eval(args)

        with patch("main.QFileDialog.getExistingDirectory", return_value=str(batch_dir)):
            self.win.choose_batch_folder()
        self.win.combo_method.setCurrentText("Cân bằng histogram")

        # 1. Chay hoan chinh tren worker thread (khac Main UI Thread)
        progress_events = []
        with patch.object(app_mod.ImageProcessingStudio, "_eval_batch_item", staticmethod(slow_tracked_eval)):
            self.win.run_batch_benchmark()
            worker = self.win._batch_worker
            self.assertIsNotNone(worker)
            worker.progress.connect(lambda d, t: progress_events.append((d, t)))
            self._wait_for_worker(worker)

        self.assertEqual(len(self.win.batch_results), 6)
        self.assertTrue(any(tid != main_tid for tid in worker_tids), "Batch worker phai chay ngoai Main Thread")
        self.assertTrue(len(progress_events) >= 1)
        self.assertTrue(self.win.btn_run_batch.isEnabled())
        self.assertTrue(self.win.btn_cancel_batch.isHidden())

        # 2. Kiem tra huy tac vu an toan khi dang chay
        def very_slow_eval(args):
            time.sleep(0.15)
            return orig_eval(args)

        with patch.object(app_mod.ImageProcessingStudio, "_eval_batch_item", staticmethod(very_slow_eval)):
            self.win.run_batch_benchmark()
            worker2 = self.win._batch_worker
            self.assertIsNotNone(worker2)
            self.assertFalse(self.win.btn_cancel_batch.isHidden())
            self.win.cancel_batch_benchmark()
            self._wait_for_worker(worker2)

        self.assertTrue(self.win.btn_run_batch.isEnabled())
        self.assertTrue(self.win.btn_cancel_batch.isHidden())
        self.assertIn("Đã hủy", self.win.statusBar().currentMessage())

    def test_tc39_compare_analytics_dialog_async_and_png_export(self):
        batch_dir = self.tmp / "batch_cmp"
        batch_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(22)
        for i in range(3):
            arr = rng.integers(50, 140, size=(48, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(batch_dir / f"cmp_{i}.png"), arr)

        with patch("main.QFileDialog.getExistingDirectory", return_value=str(batch_dir)):
            self.win.choose_batch_folder()
        self.win.combo_method.setCurrentText("Cân bằng histogram")
        self.win.run_batch_benchmark()
        self._wait_for_worker(self.win._batch_worker)
        self.assertEqual(len(self.win.batch_results), 3)

        dlg = app_mod.BatchAnalyticsDialog(
            self.win.batch_results, self.win.batch_folder,
            compare_callback=self.win._compare_all_methods_on_folder,
            compare_config_provider=self.win._build_compare_configs,
            parent=self.win
        )
        try:
            dlg.run_compare_all()
            worker = dlg._compare_worker
            self.assertIsNotNone(worker)
            self._wait_for_worker(worker)

            self.assertIsNotNone(dlg.comparison_data)
            self.assertEqual(len(dlg.comparison_data), 4)
            self.assertTrue(dlg.btn_compare_all.isEnabled())
            self.assertFalse(dlg.btn_cancel_compare.isVisible())

            chart_path = self.tmp / "chart_out.png"
            with patch("main.QFileDialog.getSaveFileName", return_value=(str(chart_path), "PNG Image (*.png)")), \
                 patch.object(QMessageBox, "information") as mock_info:
                dlg.save_chart_png()
                mock_info.assert_called_once()
            self.assertTrue(chart_path.exists())
            self.assertGreater(chart_path.stat().st_size, 1000)
        finally:
            dlg.close()

    def test_tc40_batch_worker_error_signal_handled_safely(self):
        batch_dir = self.tmp / "batch_err"
        batch_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(batch_dir / "ok.png"), np.full((20, 20, 3), 100, dtype=np.uint8))

        def exploding_eval(_args):
            raise RuntimeError("Simulated worker failure")

        with patch("main.QFileDialog.getExistingDirectory", return_value=str(batch_dir)):
            self.win.choose_batch_folder()

        with patch.object(app_mod.ImageProcessingStudio, "_eval_batch_item", staticmethod(exploding_eval)), \
             patch.object(QMessageBox, "critical") as mock_crit:
            self.win.run_batch_benchmark()
            self._wait_for_worker(self.win._batch_worker)
            mock_crit.assert_called_once()

        self.assertTrue(self.win.btn_run_batch.isEnabled())
        self.assertFalse(self.win.batch_progress.isVisible())
        self.assertFalse(self.win.btn_cancel_batch.isVisible())

    def test_tc32_diff_map_overlay_cutout_and_zoom_dialog(self):
        img = np.full((30, 30, 3), (100, 120, 140), dtype=np.uint8)
        m1 = np.zeros((30, 30), dtype=np.uint8)
        m2 = np.zeros((30, 30), dtype=np.uint8)
        m1[0:15, :] = 255   # half top
        m2[10:25, :] = 255  # shifted down

        diff = app_mod.create_diff_map(m1, m2)
        self.assertEqual(diff.shape, (30, 30, 3))
        self.assertTrue(np.array_equal(diff[12, 10], np.array([245, 245, 245], dtype=np.uint8)))  # common
        self.assertTrue(np.array_equal(diff[20, 10], np.array([40, 200, 60], dtype=np.uint8)))    # added
        self.assertTrue(np.array_equal(diff[2, 10], np.array([50, 60, 230], dtype=np.uint8)))     # removed
        self.assertTrue(np.array_equal(diff[28, 10], np.array([28, 33, 39], dtype=np.uint8)))     # bg

        ov = app_mod.create_segmented_overlay(img, m1)
        co = app_mod.create_cutout(img, m1)
        self.assertEqual(ov.shape, img.shape)
        self.assertEqual(co.shape, img.shape)
        self.assertTrue(np.array_equal(co[25, 10], np.array([24, 28, 33], dtype=np.uint8)))

        dlg = app_mod.ZoomDialog("Test Zoom", img, self.win)
        self.assertIn("30 × 30 px", dlg.windowTitle())
        dlg.close()

    def test_tc42_save_results_overwrite_confirmation_and_encode_failure(self):
        # BUG-08: hoi xac nhan khi trung ten va dem chinh xac so tep ghi thanh cong
        sample = PROJECT_DIR / "assets" / "sample_test.png"
        self.win.load_image(str(sample))
        out_dir = self.tmp / "save_confirm"
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = out_dir / "01_anh_goc.png"
        existing.write_bytes(b"KEEP_ME")

        # 1. Nguoi dung chon No -> khong ghi de tep cu
        with patch("main.QFileDialog.getExistingDirectory", return_value=str(out_dir)), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as mock_q:
            self.win.save_results()
            mock_q.assert_called_once()
        self.assertEqual(existing.read_bytes(), b"KEEP_ME")

        # 2. Nguoi dung chon Yes -> ghi de thanh cong
        with patch("main.QFileDialog.getExistingDirectory", return_value=str(out_dir)), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
             patch.object(QMessageBox, "information") as mock_info:
            self.win.save_results()
            mock_info.assert_called_once()
        self.assertNotEqual(existing.read_bytes(), b"KEEP_ME")

        # 3. Khi cv2.imencode that bai -> hien warning va khong bao luu du
        out_dir2 = self.tmp / "save_fail_enc"
        out_dir2.mkdir(parents=True, exist_ok=True)
        with patch("main.QFileDialog.getExistingDirectory", return_value=str(out_dir2)), \
             patch.object(app_mod.cv2, "imencode", return_value=(False, None)), \
             patch.object(QMessageBox, "warning") as mock_warn:
            self.win.save_results()
            mock_warn.assert_called_once()

    def test_tc43_export_report_dynamic_section3_matches_method(self):
        # BUG-09: muc 3 bao cao phan anh dung phuong phap Gamma/CLAHE thay vi van ban tinh
        sample = PROJECT_DIR / "assets" / "sample_test.png"
        self.win.load_image(str(sample))
        self.win.combo_method.setCurrentText("Biến đổi Gamma (γ)")
        self.win.sp_gamma.setValue(0.65)
        self.win.apply_enhancement()

        rep_path = self.tmp / "rep_gamma.txt"
        with patch("main.QFileDialog.getSaveFileName", return_value=(str(rep_path), "Text Files (*.txt)")), \
             patch.object(QMessageBox, "information"):
            self.win.export_report()
        sec3 = rep_path.read_text(encoding="utf-8").split("3. KẾT LUẬN")[1]
        self.assertIn("Gamma", sec3)
        self.assertIn("Chưa thực hiện phân đoạn Otsu", sec3)

    def test_tc44_read_error_logged_and_log_write_warning_and_macos_open(self):
        # BUG-10: ghi nguyen nhan loi doc anh vao log + canh bao status bar khi ghi log loi + nhanh macOS
        bad = self.tmp / "bad_diag.png"
        bad.write_bytes(b"invalid-img")
        with patch.object(QMessageBox, "warning"):
            self.win.load_image(str(bad))
        self.assertIn("bad_diag.png", self.win.log_box.toPlainText())
        self.assertTrue(len(app_mod.get_last_image_read_error()) > 0)

        # Gia lap loi ghi file log -> khong crash, hien canh bao tren status bar
        with patch("builtins.open", side_effect=PermissionError("disk locked")):
            self.win.log("Test ghi log khi bi khoa")
        self.assertIn("Không thể ghi tệp nhật ký", self.win.statusBar().currentMessage())

        # Kiem tra nhanh macOS trong open_log_directory()
        with patch.object(app_mod.sys, "platform", "darwin"), \
             patch("subprocess.Popen") as mock_popen:
            self.win.open_log_directory()
            mock_popen.assert_called_once()
            self.assertEqual(mock_popen.call_args[0][0][0], "open")

    def test_tc45_race_load_single_image_mid_batch_ignores_stale_results(self):
        # BUG-12: mo anh don giua luc batch dang chay khong duoc de signal tre tu worker cu ghi de state
        batch_dir = self.tmp / "batch_race"
        batch_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(77)
        for i in range(8):
            cv2.imwrite(str(batch_dir / f"r_{i:02d}.png"), rng.integers(20, 200, (50, 50, 3), dtype=np.uint8))

        orig_eval = app_mod.ImageProcessingStudio._eval_batch_item

        def slow_eval(args):
            time.sleep(0.06)
            return orig_eval(args)

        with patch("main.QFileDialog.getExistingDirectory", return_value=str(batch_dir)):
            self.win.choose_batch_folder()

        with patch.object(app_mod.ImageProcessingStudio, "_eval_batch_item", staticmethod(slow_eval)):
            self.win.run_batch_benchmark()
            time.sleep(0.15)  # cho vai anh hoan thanh de worker co ket qua dang do
            self.win.load_image(str(PROJECT_DIR / "assets" / "sample_test.png"), from_batch=False)
            QApplication.processEvents()
            time.sleep(0.05)
            QApplication.processEvents()

        self.assertIsNone(self.win.batch_folder)
        self.assertEqual(len(self.win.batch_results), 0)
        self.assertFalse(self.win.btn_export_batch.isEnabled())
        self.assertFalse(self.win.btn_batch_charts.isEnabled())
        self.assertTrue(self.win.batch_panel.isHidden())
        self.assertIn("Đã mở:", self.win.statusBar().currentMessage())


if __name__ == "__main__":
    unittest.main(verbosity=2)
