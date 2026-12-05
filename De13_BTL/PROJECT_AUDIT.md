# Báo cáo Khảo sát & Kiểm thử Dự án (Project Audit Report)

- **Dự án:** Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (Đề tài 13)
- **Đường dẫn mã nguồn chính:** `De13_BTL/main.py` (`4.038` dòng)
- **Ngày thực hiện khảo sát & kiểm thử:** `2026-12-05`
- **Môi trường kiểm thử thực tế:** Windows, Python `3.12.9` (`.venv`), `PySide6 6.12.0`, `opencv-python 5.0.0.93`, `numpy 2.5.4`, `matplotlib 3.11.2`, `pillow 13.0.0`, chạy ở chế độ `QT_QPA_PLATFORM=offscreen`.
- **Nguyên tắc thực hiện:** Bảo toàn 100% mã nguồn `De13_BTL/main.py` và các thuật toán đang hoạt động (không tự ý chỉnh sửa mã nguồn ứng dụng); chỉ bổ sung bộ kiểm thử tự động và hệ thống tài liệu kỹ thuật/hỗ trợ vận hành.

---

## 1. Chức năng đã có (Inventory từ Source Code)

Qua khảo sát toàn bộ `De13_BTL/main.py`, `De13_BTL/requirements.txt`, `De13_BTL/assets/` và `De13_BTL/logs/`, ứng dụng đã triển khai đầy đủ các nhóm chức năng sau:

1. **Nạp ảnh đa định dạng & kéo thả (`read_image_universal`, `ImageCanvas`, `load_image`):**
   - Pipeline đọc ảnh 3 tầng: `OpenCV (np.fromfile + cv2.imdecode)` → `Pillow (PIL + ImageOps.exif_transpose + pillow_heif tùy chọn)` → `Qt QImage`.
   - Hỗ trợ đường dẫn tiếng Việt Unicode, kéo thả tệp trực tiếp vào khung ảnh gốc, phím tắt `Ctrl+O` / `Ctrl+Shift+O` / `Ctrl+S`.
2. **Hiển thị ảnh màu & ảnh xám (`ImageCanvas`, `ZoomDialog`):**
   - Hiển thị ảnh gốc và ảnh sau nâng cao song song, giữ nguyên tỷ lệ (`KeepAspectRatio`), có cache `QPixmap` theo DPI.
   - Cho phép bật/tắt độc lập chế độ **Xem ảnh xám** cho từng khung ảnh.
   - Nhấp đúp chuột vào bất kỳ khung ảnh nào (ảnh gốc, ảnh sau nâng cao, Otsu, bản đồ sai khác) để mở cửa sổ phóng to `ZoomDialog`.
3. **Tính Histogram & Trực quan hóa (`calculate_histogram`, `PlotCanvas`):**
   - Cài đặt bằng `np.bincount(..., minlength=256)` (không dùng `cv2.calcHist`).
   - Vẽ song song 2 đồ thị Histogram (trước & sau nâng cao), tự động đánh dấu đường ngưỡng Otsu $T$ khi đã phân đoạn.
4. **4 Thuật toán nâng cao chất lượng ảnh (tự cài đặt bằng NumPy, xử lý trên kênh $L$ của CIE LAB đối với ảnh màu):**
   - **Cân bằng Histogram (`histogram_equalization`):** dựa trên CDF chuẩn hóa bằng LUT 256 mức.
   - **Kéo giãn tương phản tuyến tính (`contrast_stretch`):** hỗ trợ tự động Min-Max hoặc tùy chỉnh 4 tham số `[r_min, r_max] -> [s_min, s_max]` qua bộ Slider + SpinBox đồng bộ hai chiều.
   - **CLAHE (`clahe_enhance`):** chia lưới $G \times G$ (`2..16`), cắt đỉnh theo `clip_limit` (`1.0..10.0`), phân phối lại phần dư và nội suy song tuyến tính (Bilinear) theo khối.
   - **Biến đổi Gamma (`gamma_correction`):** LUT $255 \cdot (r/255)^\gamma$ với $\gamma \in [0.20, 3.50]$ và 3 preset nhanh (`0.60`, `1.00`, `1.60`).
5. **Phân đoạn ngưỡng Otsu & So sánh mặt nạ (`otsu_threshold_full`, `compute_mask_metrics`, `create_diff_map`, `create_segmented_overlay`, `create_cutout`):**
   - Tự cài đặt tối đa hóa phương sai giữa hai lớp $\sigma_B^2(t)$ (không dùng `cv2.threshold(..., THRESH_OTSU)`).
   - 3 chế độ hiển thị: *Mặt nạ nhị phân*, *Phủ màu đối tượng (Overlay + Contour)*, *Tách riêng đối tượng (Cutout)*.
   - Bản đồ sai khác 4 màu (đồng thuận / bổ sung / loại bỏ / nền chung) và đồ thị đường cong phương sai $\sigma_B^2(t)$.
   - Chỉ số IoU (Jaccard), Dice (F1), % sai khác; hỗ trợ nạp mặt nạ chuẩn **Ground Truth** (`load_ground_truth`) để tính $\Delta \text{IoU}$ và $\Delta \text{Dice}$.
6. **So sánh định lượng trước & sau (`calculate_image_stats`, `compute_pair_quality_metrics`, `evaluate_enhancement_outcome`):**
   - Tính `min`, `max`, `range`, `mean`, `variance`, `std`, `median`, `entropy`, `sharpness` (gradient), `clip_rate`, `MSE`, `PSNR`, `SSIM`, `AMBE`, `CII` và điểm đánh giá tổng hợp $\Delta Q$ (`Tốt hơn` / `Tương đương` / `Xấu đi`).
   - Hiển thị trực quan qua **Bảng 1** (chỉ số trọng tâm) và **Bảng 2** (thông số chi tiết).
7. **Thống kê thực nghiệm hàng loạt nhiều ảnh (`choose_batch_folder`, `run_batch_benchmark`, `BatchAnalyticsDialog`, `export_batch_csv`):**
   - Xử lý song song thư mục ảnh bằng `ThreadPoolExecutor`, đi kèm bộ dữ liệu sẵn có `assets/1-30/` (30 ảnh) và `assets/dataset_100/` (100 ảnh).
   - Bộ lọc kết quả, 4 thẻ KPI, nhấp đúp dòng để nạp lại ảnh đúng tham số, cửa sổ biểu đồ đối chiếu cả 4 phương pháp & lưu PNG 200 DPI, xuất CSV UTF-8-BOM.
8. **Lưu kết quả & Nhật ký vận hành (`save_results`, `export_report`, `log`, `init_history_log`):**
   - Xuất 4–9 ảnh PNG kết quả và báo cáo tổng hợp `.txt` (UTF-8).
   - Ghi nhật ký bền vững theo ngày tại `De13_BTL/logs/history_YYYY-MM-DD.log` và nạp lại lịch sử trong ngày khi khởi động.

---

## 2. Chức năng đã kiểm thử (Kết quả thực thi thực tế)

Bộ kiểm thử tự động đã được xây dựng tại `De13_BTL/tests/test_app.py` và chạy trực tiếp bằng lệnh:
```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
```

**Tổng hợp kết quả thực thi:** `30` test cases chạy trong `12.532s` — **29 PASS / 1 FAIL**.

| Mã TC | Nhóm chức năng | Mô tả kịch bản kiểm thử | Kết quả thực tế |
| :--- | :--- | :--- | :--- |
| TC-01 | Mở ảnh | Mở ảnh mẫu hợp lệ `assets/sample_test.png` và `assets/thiennhien.jpg` (3 kênh `uint8`) | **PASS** |
| TC-02 | Mở ảnh (Unicode) | Lưu và mở lại ảnh nằm trong đường dẫn & tên tệp tiếng Việt có dấu | **PASS** |
| TC-03 | Mở ảnh (Fallback) | Đọc tệp `.gif` qua nhánh fallback Pillow (cả màu BGR và ảnh xám) | **PASS** |
| TC-04 | Dữ liệu không hợp lệ | Mở đường dẫn tệp không tồn tại → trả `None`, không crash | **PASS** |
| TC-05 | Dữ liệu không hợp lệ | Mở tệp ảnh rỗng `0 byte` → trả `None`, không crash | **PASS** |
| TC-06 | Dữ liệu không hợp lệ | Mở tệp văn bản đổi đuôi `.png` (corrupt) → trả `None`, không crash | **PASS** |
| TC-07 | Dữ liệu không hợp lệ | Truyền đường dẫn thư mục thay vì tệp → trả `None`, không crash | **PASS** |
| TC-08 | Dữ liệu không hợp lệ | Mở tệp JPEG bị cắt ngắn còn 40 byte header → trả `None`, không crash | **PASS** |
| TC-09 | Tính Histogram | Kiểm tra tần suất đếm chính xác và tổng bằng số pixel trên ảnh biết trước | **PASS** |
| TC-10 | Tính Histogram | Đối chiếu `calculate_histogram()` khớp tuyệt đối 100% với `cv2.calcHist` | **PASS** |
| TC-11 | Contrast Stretching | Kéo giãn tự động ảnh dải hẹp `[50..150]` ra đủ `[0..255]`, tăng $\sigma$ | **PASS** |
| TC-12 | Contrast Stretching | Kéo giãn tùy chỉnh `r=[50,150] -> s=[10,210]` với pixel ngoài biên `20` và `220` | **FAIL** *(xem BUG-01)* |
| TC-13 | Contrast Stretching (Biên) | Ảnh đồng nhất màu (`all 120`) trả bản sao nguyên vẹn, không chia cho 0 | **PASS** |
| TC-14 | Histogram Equalization | Mở rộng tương phản ảnh dải hẹp `[80..120]` ra `[0..255]`, $\sigma$ tăng > 2× | **PASS** |
| TC-15 | Histogram Equalization (Biên) | Ảnh đen hoàn toàn (`all 0`) trả nguyên vẹn, không lỗi chia cho 0 | **PASS** |
| TC-16 | CLAHE & Gamma | CLAHE tăng tương phản cục bộ; Gamma `0.5` sáng hơn, `2.0` tối hơn, `1.0` giữ nguyên | **PASS** |
| TC-17 | CLAHE (Biên) | Ảnh siêu nhỏ `2×2` tự động giảm lưới / fallback sang HE không crash | **PASS** |
| TC-18 | Ảnh màu (CIE LAB) | Cả 4 phương pháp giữ kênh màu $A, B$ ổn định (lệch trung bình $< 8$ mức 8-bit) | **PASS** |
| TC-19 | Otsu Thresholding | Ảnh 2 đỉnh (bimodal) cho ngưỡng $T$ khớp `cv2.THRESH_OTSU` (sai số $\le 1$) | **PASS** |
| TC-20 | Otsu (Biên) | Khảo sát hành vi ảnh đồng nhất `all 128`: ghi nhận `T=0`, mặt nạ 100% trắng *(xem BUG-04)* | **PASS** *(probe)* |
| TC-21 | So sánh định lượng | Kiểm chứng chính xác công thức `IoU`, `Dice`, `diff_rate`, `MSE`, `PSNR`, `SSIM`, `AMBE`, `CII` | **PASS** |
| TC-22 | Trường hợp biên `1×1` | Ảnh màu `1×1` chạy cả 4 phương pháp & thống kê không crash; ghi nhận `cii=0.0` *(xem BUG-05)* | **PASS** *(probe)* |
| TC-23 | Trường hợp biên `0×0` | Mảng rỗng `0×0` truyền vào `contrast_stretch()` phát sinh `ValueError` *(xem BUG-06)* | **PASS** *(probe)* |
| TC-24 | GUI — Mở & Hiển thị màu | `load_image()` hiển thị `Format_RGB888`, bật/tắt *Xem ảnh xám* chuyển sang `Format_Grayscale8` | **PASS** |
| TC-25 | GUI — Ảnh hỏng | Nạp tệp corrupt hiện `QMessageBox.warning`, giữ trạng thái ban đầu, nút Lưu vẫn tắt | **PASS** |
| TC-26 | GUI — 4 Phương pháp & Bảng | Chạy lần lượt HE, Stretch, CLAHE, Gamma; kiểm tra Histogram, Bảng 1, Bảng 2 và `reset()` | **PASS** |
| TC-27 | GUI — Otsu & Ground Truth | Chạy Otsu, chuyển đủ 3 chế độ hiển thị, nạp GT khác kích thước tự resize & tính `IoU vs GT` | **PASS** |
| TC-28 | GUI — Lưu ảnh & Xuất báo cáo | Lưu đủ `9` tệp PNG đọc lại được hợp lệ; xuất `BaoCao_Test.txt` đủ nội dung thống kê & Otsu | **PASS** |
| TC-29 | GUI — Batch & Xuất CSV | Quét thư mục gồm 2 ảnh hợp lệ + 1 ảnh hỏng → xử lý 2 ảnh không crash, xuất CSV 3 dòng | **PASS** |
| TC-30 | GUI — Khi chưa mở ảnh | Nhấn Nâng cao / Otsu / Lưu ảnh / Xuất báo cáo khi chưa chọn ảnh → hiện `QMessageBox.information` | **PASS** |

*Ngoài ra, đã chạy thêm một script kiểm chứng độc lập xác nhận hành vi của `contrast_stretch([20,50,100,150,220], 50, 150, 10, 210)` trả về `[0, 10, 110, 210, 255]` và ảnh PNG RGBA trong suốt hoàn toàn đi qua `read_image_universal()` trả BGR `[0, 0, 255]` thay vì ghép nền trắng.*

### Phần chưa thực hiện kiểm thử tự động
- Tương tác chuột thực tế (drag & drop trực quan từ Windows Explorer, phóng to `ZoomDialog` trên màn hình độ phân giải khác nhau / DPI scaling 125%–150%, render trực quan cửa sổ `BatchAnalyticsDialog` và lưu PNG biểu đồ 200 DPI).
- Kiểm thử tải nặng (stress test) trên thư mục hàng nghìn ảnh độ phân giải 4K+.
- Kiểm thử trên hệ điều hành Linux và macOS (chỉ kiểm thử trên Windows).

---

## 3. Lỗi đã phát hiện (Defects & Technical Findings)

| Mã lỗi | Mức độ | Vị trí (`main.py` / tệp) | Mô tả lỗi & Bằng chứng | Hướng xử lý đề xuất (cho L3 Developer) |
| :--- | :--- | :--- | :--- | :--- |
| **BUG-01** | **High** (Chức năng) | `De13_BTL/main.py:160` (`contrast_stretch`) | **Sai biên kẹp đầu ra khi tùy chỉnh `[s_min, s_max]`:** dòng 160 dùng `np.clip(..., 0.0, 255.0)` thay vì `np.clip(..., out_low, out_high)`. Kiểm thử `TC-12` với `r=[50,150] -> s=[10,210]` trên `[20, 50, 100, 150, 220]` cho ra `[0, 10, 110, 210, 255]` thay vì `[10, 10, 110, 210, 210]`. | Sửa dòng 160 thành `np.clip(..., out_low, out_high)` (và đảm bảo `out_low <= out_high`). |
| **BUG-02** | **Medium** (Triển khai) | `De13_BTL/requirements.txt` | **Thiếu khai báo `pillow`:** `main.py` dựa vào `PIL` để đọc GIF/ICO/TGA/PSD/RGBA và `exif_transpose`, nhưng `requirements.txt` chỉ có `numpy`, `opencv-python`, `PySide6`, `matplotlib`. Cài mới từ `requirements.txt` sẽ mất nhánh fallback Pillow. | Bổ sung `pillow>=10.0` (và ghi chú `pillow-heif` tùy chọn) vào `requirements.txt`. |
| **BUG-03** | **Medium** (Chức năng ảnh màu) | `De13_BTL/main.py:76-81` (`read_image_universal`) | **Mất xử lý nền trong suốt (RGBA) ở tầng OpenCV:** ảnh PNG có kênh Alpha đi qua tầng 1 `cv2.imdecode(..., cv2.IMREAD_COLOR)` bỏ thẳng kênh alpha (probe thực tế: pixel trong suốt hoàn toàn `alpha=0, RGB=(255,0,0)` hiện ra màu đỏ đặc `[0, 0, 255]`), trái ngược với logic ghép nền trắng đã viết ở tầng 2 Pillow (dòng 96–99). | Đọc với `cv2.IMREAD_UNCHANGED`; nếu có 4 kênh BGRA thì alpha-composite lên nền trắng trước khi trả BGR 3 kênh. |
| **BUG-04** | **Medium** (Edge case) | `De13_BTL/main.py:300-322` (`otsu_threshold_full`) | **Ảnh đồng nhất màu cho mặt nạ Otsu toàn trắng 100%:** khi mọi pixel có cùng giá trị $> 0$ (ví dụ `128`), `variance` toàn 0 nên `argmax` trả `T=0`, dẫn đến `(128 > 0) * 255` đánh dấu 100% ảnh là đối tượng (`TC-20`). Nếu `gray_image.size == 0`, chia cho `0.0` tạo `NaN`. | Kiểm tra sớm nếu ảnh rỗng hoặc `min == max` thì trả `T = int(gray_image.flat[0])` và mặt nạ toàn `0` (kèm thông báo UI). |
| **BUG-05** | **Low** (Nhất quán số liệu) | `De13_BTL/main.py:489` vs `:2931` | **Không nhất quán chỉ số `CII` với ảnh đồng nhất (`std == 0`):** khi mới mở ảnh, `_update_proc_cache(is_same_as_orig=True)` gán `cii = 1.0`; sau khi chạy xử lý cho ra ảnh giống hệt gốc, `compute_pair_quality_metrics()` tính `0.0 / 1e-5 = 0.0` (`TC-22`). | Nếu `std1 < 1e-5` và `std2 < 1e-5`, trả `cii = 1.0`. |
| **BUG-06** | **Low** (Validation) | `De13_BTL/main.py:153, 763` | **Thiếu bảo vệ mảng rỗng / sai kiểu dữ liệu ở các hàm lõi:** `contrast_stretch` raise `ValueError` với mảng `0×0` (`TC-23`); `compute_mask_metrics` chia cho `0.0` nếu `mask.size == 0`; `calculate_histogram` gộp cả 3 kênh nếu gọi trực tiếp với ảnh BGR. | Thêm guard kiểm tra `size == 0` và `ndim`/`dtype` ở đầu các hàm công khai. |
| **BUG-07** | **Medium** (UX / Vận hành) | `De13_BTL/main.py:3509-3517, 3565-3579` | **Batch Benchmark & So sánh 4 phương pháp chạy trên Main UI Thread:** vòng lặp `pool.map` chặn luồng Qt (đặc biệt `_compare_all_methods_on_folder` không gọi `processEvents()`), có thể làm UI bị *Not Responding* trên thư mục ảnh lớn và không có nút hủy. Tệp ảnh lỗi trong thư mục bị bỏ qua im lặng không báo số lượng bỏ qua (`TC-29`). | Chuyển sang `QThread`/`QRunnable` phát tín hiệu tiến độ, thêm nút Hủy và thống kê số tệp lỗi bị bỏ qua (`skipped`). |
| **BUG-08** | **Low** (An toàn dữ liệu) | `De13_BTL/main.py:3920-3925` (`save_results`) | **Ghi đè tệp không cảnh báo & không kiểm tra cờ `ok`:** lưu cố định `01_anh_goc.png`..`09_...png`, tự động ghi đè tệp cũ trong thư mục đích; nếu `cv2.imencode` trả `ok=False` vẫn thông báo đã lưu đủ `len(outputs)` tệp. | Hỏi xác nhận khi trùng tên hoặc tạo thư mục con theo timestamp; đếm đúng số tệp ghi thành công. |
| **BUG-09** | **Low** (Báo cáo) | `De13_BTL/main.py:4009-4015` (`export_report`) | **Kết luận mục 3 trong báo cáo `.txt` bị viết cứng (static):** luôn in nhận xét chung cho Kéo giãn & HE ngay cả khi người dùng chạy CLAHE, Gamma, chưa nâng cao ảnh hoặc ảnh có kết luận `Xấu đi`. | Sinh nội dung mục 3 động theo `self.method_used`, `verdict` và `self.otsu`. |
| **BUG-10** | **Low** (Supportability / Cross-platform) | `De13_BTL/main.py:82, 104, 122, 2744, 2775` | **Nuốt lỗi im lặng & chưa hỗ trợ macOS khi mở thư mục log:** `read_image_universal()` và `log()` bắt `except Exception: pass` làm khó truy vết nguyên nhân lỗi khi hỗ trợ L1/L2; `open_log_directory()` dùng `xdg-open` cho nhánh ngoài Windows (không chạy trên macOS `darwin`). | Ghi lý do lỗi vào logger/status bar; bổ sung nhánh `sys.platform == "darwin"` dùng `["open", str(LOGS_DIR)]`. |
| **BUG-11** | **Low** (Maintainability) | `De13_BTL/main.py` | **Mã nguồn thừa (Dead code) & lệch đường dẫn:** hằng `DATASET_100_DIR = BASE_DIR / "dataset_100"` (dòng 43) và hàm `generate_diverse_100_dataset()` (dòng 612) không được gọi (dữ liệu thực nằm ở `assets/dataset_100`); CSS selector `#btnOpen` (dòng 2470) không khớp `objectName("primary")` của `btn_open`; import thừa `QButtonGroup`, `QStackedWidget`, `QScrollArea`, `QCursor`. | Dọn mã thừa khi refactor tách module ở giai đoạn sau. |

---

## 4. Lỗi đã sửa

- **Trên mã nguồn ứng dụng (`De13_BTL/main.py` và `De13_BTL/requirements.txt`):** **0 lỗi đã sửa** — giữ nguyên vẹn 100% mã nguồn và thuật toán hiện có theo yêu cầu không tự ý chỉnh sửa/viết lại ứng dụng; toàn bộ lỗi tìm thấy đã được ghi nhận kèm bằng chứng test case và bản vá đề xuất ở Mục 3.
- **Trên hệ thống tài liệu & kiểm thử:**
  - Đã khắc phục tình trạng **README cũ bị lỗi thời** (README trước đây chỉ mô tả 2 thuật toán, ghi nhầm `np.unique` thay vì `np.bincount`, thiếu CLAHE/Gamma/Batch Benchmark/PSNR/SSIM/AMBE/CII và thiếu cấu trúc thư mục thực tế) bằng cách cập nhật lại toàn diện `De13_BTL/README.md`.
  - Đã khắc phục việc **chưa có kiểm thử tự động** bằng cách tạo và thực thi `De13_BTL/tests/test_app.py` (30 test cases).
  - Đã khắc phục việc **chưa có tài liệu vận hành & người dùng** bằng cách xây dựng `De13_BTL/TROUBLESHOOTING.md` và `De13_BTL/USER_GUIDE.md`.

---

## 5. Những phần chưa hoàn thiện

1. **Bản vá cho `BUG-01` đến `BUG-10` trong `main.py` và `requirements.txt`:** cần quyết định/chỉ định áp dụng cụ thể trước khi sửa mã nguồn (ưu tiên cao nhất: `BUG-01` kẹp biên `contrast_stretch` và `BUG-02` bổ sung `pillow` vào `requirements.txt`).
2. **Tách kiến trúc module (Modularization):** toàn bộ `4.038` dòng hiện nằm trong một tệp `main.py` duy nhất; nên tách thành `core/algorithms.py`, `core/metrics.py`, `core/io_utils.py`, `ui/widgets.py`, `ui/main_window.py` để dễ bảo trì và mở rộng.
3. **Đa luồng không chặn UI cho Batch Processing:** chuyển `run_batch_benchmark()` và `_compare_all_methods_on_folder()` sang `QThread` có nút hủy và báo cáo tệp lỗi bị bỏ qua.
4. **Ảnh chụp màn hình thực tế (`Screenshots`):** chưa có ảnh chụp màn hình giao diện đặt trong `De13_BTL/assets/screenshots/` để nhúng trực tiếp vào `README.md` cho portfolio.
5. **Đóng gói phát hành & CI:** chưa có cấu hình đóng gói tệp thực thi `.exe` (PyInstaller) và chưa thiết lập GitHub Actions tự động chạy `unittest` khi push code.
6. **Kiểm thử thủ công trên giao diện thật (Manual UAT):** cần bổ sung lượt kiểm thử tay cho thao tác kéo thả từ Explorer, High-DPI scaling trên Windows, và lưu ảnh biểu đồ từ `BatchAnalyticsDialog`.
