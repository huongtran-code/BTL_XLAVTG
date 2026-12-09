# Báo cáo Kiểm định Hệ thống, Kiểm thử & Bảo trì (Project Audit & Maintenance Report)

- **Dự án:** Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (`De13_BTL`)
- **Mã nguồn chính:** `De13_BTL/main.py` (`4.525` dòng) | **Bộ kiểm thử:** `De13_BTL/tests/test_app.py` (`45` test cases)
- **Môi trường kiểm chứng thực tế:** Windows, Python `3.12.9` (`.venv`), `PySide6 6.12.0`, `opencv-python 5.0.0.93`, `numpy 2.5.4`, `matplotlib 3.11.2`, `pillow 13.0.0`.
- **Cập nhật lần cuối:** `2026-12-09` (hợp nhất toàn bộ khảo sát, ma trận 45 test cases và 3 đợt xử lý lỗi `BUG-01..10`, `BUG-12`).

---

## 1. Kiểm kê Chức năng & Kiến trúc Hiện tại

1. **Nạp ảnh đa định dạng & kéo thả (`read_image_universal`, `ImageCanvas`, `load_image`):**
   - Pipeline đọc ảnh 3 tầng: `OpenCV (np.fromfile + cv2.imdecode)` → `Pillow (PIL + exif_transpose + pillow_heif tùy chọn)` → `Qt QImage`.
   - Hỗ trợ đường dẫn tiếng Việt Unicode, kéo thả tệp trực tiếp, và xử lý đồng nhất ảnh PNG/BGRA có kênh Alpha (ghép nền trắng `(255, 255, 255)` trên cả 3 tầng).
2. **Hiển thị ảnh màu & ảnh xám (`ImageCanvas`, `ZoomDialog`):**
   - Hiển thị song song Ảnh gốc / Ảnh sau nâng cao, bảo toàn tỷ lệ khung hình, bật/tắt độc lập chế độ **Xem ảnh xám**, nhấp đúp phóng to toàn màn hình.
3. **Tính & trực quan hóa Histogram (`calculate_histogram`, `PlotCanvas`):**
   - Tự cài đặt bằng `np.bincount(..., minlength=256)` (không dùng `cv2.calcHist`), vẽ song song trước/sau kèm đường đánh dấu ngưỡng Otsu $T$.
4. **4 thuật toán nâng cao chất lượng ảnh (tự cài đặt bằng NumPy, xử lý trên kênh $L$ trong không gian màu CIE LAB đối với ảnh màu):**
   - **Cân bằng Histogram (`histogram_equalization`):** LUT 256 mức theo CDF chuẩn hóa.
   - **Kéo giãn tương phản tuyến tính (`contrast_stretch`):** hỗ trợ tự động Min-Max và tùy chỉnh `[r_min, r_max] -> [s_min, s_max]` với kiểm tra hợp lệ tham số và kẹp chính xác biên `[out_low, out_high]`.
   - **CLAHE (`clahe_enhance`):** lưới $G \times G$ (`2..16`), `clip_limit` (`1.0..10.0`), nội suy song tuyến tính theo khối.
   - **Biến đổi Gamma (`gamma_correction`):** LUT $255 \cdot (r/255)^\gamma$ với $\gamma \in [0.20, 3.50]$ và 3 preset nhanh.
5. **Phân đoạn ngưỡng Otsu & So sánh mặt nạ (`otsu_threshold_full`, `compute_mask_metrics`, `create_diff_map`, `create_segmented_overlay`, `create_cutout`):**
   - Tự cài đặt tối đa hóa phương sai giữa hai lớp $\sigma_B^2(t)$ (không dùng `cv2.threshold(..., THRESH_OTSU)`), xử lý an toàn ảnh rỗng (`ValueError`) và ảnh đồng nhất (`min == max = c` → `T = c`, `mask` toàn `0`, `variance` toàn `0.0`).
   - 3 chế độ xem (*Binary Mask*, *Color Overlay + Contour*, *Cutout*), bản đồ sai khác 4 màu, đồ thị $\sigma_B^2(t)$, hỗ trợ nạp **Ground Truth** tính $\Delta \text{IoU}$ / $\Delta \text{Dice}$.
6. **Đánh giá chất lượng định lượng (`calculate_image_stats`, `compute_pair_quality_metrics`, `evaluate_enhancement_outcome`):**
   - Tính `min`, `max`, `range`, `mean`, `variance`, `std`, `median`, `entropy`, `sharpness`, `clip_rate`, `MSE`, `PSNR`, `SSIM`, `AMBE`, `CII` và kết luận tổng hợp $\Delta Q$ (`Tốt hơn` / `Tương đương` / `Xấu đi`).
7. **Thống kê thực nghiệm hàng loạt bất đồng bộ (`BatchBenchmarkWorker`, `CompareMethodsWorker`, `BatchAnalyticsDialog`, `export_batch_csv`):**
   - Chạy hoàn toàn ngoài Main UI Thread bằng `QThread` + Signal/Slot kết hợp `ThreadPoolExecutor`, có thanh tiến độ, nút **Hủy thống kê / Hủy so sánh**, đếm số tệp hỏng bị bỏ qua (`skipped`), dọn luồng an toàn trong `closeEvent()`, xuất CSV UTF-8-BOM và lưu biểu đồ PNG 200 DPI.
8. **Lưu kết quả & Nhật ký vận hành (`save_results`, `export_report`, `log`, `init_history_log`):**
   - Xuất 4–9 ảnh PNG, xuất báo cáo `.txt` UTF-8 và ghi nhật ký thao tác theo ngày tại `De13_BTL/logs/history_YYYY-MM-DD.log`.

---

## 2. Kết quả Kiểm thử Thực tế (40 Automated Tests + Real Windows GUI)

### 2.1. Tiến trình kiểm thử qua các đợt bảo trì

| Mốc kiểm thử | Lệnh thực thi | Tổng TC | PASS | FAIL | Thời gian | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Khảo sát ban đầu (chưa vá lỗi) | `unittest discover -s De13_BTL/tests -v` (`offscreen`) | `30` | `29` | `1` | `12.532s` | `TC-12` FAIL phát hiện `BUG-01` |
| Sau Đợt sửa 1 (`BUG-01`, `BUG-02`, `BUG-03`) | `unittest discover -s De13_BTL/tests -v` (`offscreen`) | `36` | `36` | `0` | `11.745s` | Bổ sung hồi quy `TC-31..36` |
| Sau Đợt sửa 2 (`BUG-04`, `BUG-07`) | `unittest discover -s De13_BTL/tests -v` (`offscreen`) | `40` | `40` | `0` | `16.695s` | Bổ sung hồi quy `TC-37..40` |
| **Sau Đợt sửa 3 (`BUG-05, 06, 08, 09, 10, 12`) — Hiện hành** | `unittest discover -s De13_BTL/tests -v` (`offscreen`) | **`45`** | **`45`** | **`0`** | **`17.161s`** | Bổ sung hồi quy `TC-41..45` |

### 2.2. Ma trận 45 Test Cases hiện hành (`De13_BTL/tests/test_app.py`)

#### Nhóm 1 — Mở ảnh & Dữ liệu đầu vào không hợp lệ (`TC-01` – `TC-08`)
| ID | Kịch bản kiểm thử | Kết quả |
| :--- | :--- | :---: |
| `TC-01` | Mở ảnh hợp lệ `assets/sample_test.png` và `assets/thiennhien.jpg` (3 kênh BGR `uint8`) | **PASS** |
| `TC-02` | Lưu và mở ảnh trong thư mục / tên tệp tiếng Việt Unicode có dấu | **PASS** |
| `TC-03` | Đọc tệp `.gif` qua tầng fallback Pillow (chế độ màu và ảnh xám) | **PASS** |
| `TC-04` | Mở tệp không tồn tại → trả `None`, không crash | **PASS** |
| `TC-05` | Mở tệp rỗng `0 byte` → trả `None`, không crash | **PASS** |
| `TC-06` | Mở tệp văn bản đổi đuôi `.png` (corrupt) → trả `None`, không crash | **PASS** |
| `TC-07` | Truyền đường dẫn thư mục thay vì tệp → trả `None`, không crash | **PASS** |
| `TC-08` | Mở tệp JPEG bị cắt cụt còn 40 byte header → trả `None`, không crash | **PASS** |

#### Nhóm 2 — Thuật toán cốt lõi & Trường hợp biên (`TC-09` – `TC-23`, `TC-37`)
| ID | Kịch bản kiểm thử | Kết quả |
| :--- | :--- | :---: |
| `TC-09` | Tính Histogram 256 mức xám: kiểm tra từng bin và tổng pixel chính xác | **PASS** |
| `TC-10` | Đối chiếu `calculate_histogram()` khớp tuyệt đối 100% với `cv2.calcHist` | **PASS** |
| `TC-11` | Contrast Stretching tự động Min-Max mở rộng `[50..150]` ra `[0..255]`, tăng $\sigma$ | **PASS** |
| `TC-12` | Contrast Stretching tùy chỉnh `[20, 50, 100, 150, 220]` (`r=[50,150]`, `s=[10,210]`) → `[10, 10, 110, 210, 210]` *(FAIL trước khi sửa BUG-01 → PASS sau sửa)* | **PASS** |
| `TC-13` | Contrast Stretching ảnh đồng nhất (`all 120`) trả bản sao nguyên vẹn, không chia cho 0 | **PASS** |
| `TC-14` | Histogram Equalization ảnh tương phản thấp `[80..120]` mở rộng `[0..255]`, $\sigma$ tăng > 2× | **PASS** |
| `TC-15` | Histogram Equalization ảnh đen toàn phần (`all 0`) trả bản sao nguyên vẹn | **PASS** |
| `TC-16` | CLAHE tăng $\sigma$ cục bộ; Gamma `0.5` sáng hơn, `2.0` tối hơn, `1.0` giữ nguyên | **PASS** |
| `TC-17` | CLAHE ảnh siêu nhỏ `2×2` tự giảm lưới / fallback sang HE không crash | **PASS** |
| `TC-18` | Ảnh màu CIE LAB qua cả 4 phương pháp giữ sắc độ kênh $A, B$ ổn định (lệch TB $< 8$) | **PASS** |
| `TC-19` | Otsu ảnh 2 đỉnh (mean `50` vs `200`) khớp `cv2.THRESH_OTSU` (sai số $\le 1$) | **PASS** |
| `TC-20` | Otsu ảnh đồng nhất `128` trả `T=128`, `mask` toàn `0`, `var` toàn `0.0` hữu hạn *(sau BUG-04)* | **PASS** |
| `TC-21` | Kiểm chứng chính xác công thức `IoU`, `Dice`, `diff_rate`, `MSE`, `PSNR`, `SSIM`, `AMBE`, `CII` | **PASS** |
| `TC-22` | Ảnh màu `1×1` chạy đủ 4 phương pháp & thống kê không crash; `CII=1.0` nhất quán *(sau BUG-05)* | **PASS** |
| `TC-23` | Mảng rỗng `0×0` truyền vào `contrast_stretch()` raise `ValueError` | **PASS** |
| `TC-37` | Bộ biên đầy đủ cho Otsu: ảnh toàn đen (`T=0`), toàn trắng (`T=255`), đồng nhất `128` (`T=128`), mảng rỗng & `None` (`ValueError`, không `NaN`), ảnh 2 vùng sáng tối `30` vs `220` tách đúng 100% | **PASS** |
| `TC-41` | Hồi quy `BUG-06`: guard đầu vào cho `calculate_histogram` (chặn `None`/3 kênh), `compute_pair_quality_metrics` & `compute_mask_metrics` (chặn rỗng & lệch kích thước) | **PASS** |

#### Nhóm 3 — Tích hợp giao diện PySide6 & Hồi quy (`TC-24` – `TC-36`, `TC-38` – `TC-40`)
| ID | Kịch bản kiểm thử | Kết quả |
| :--- | :--- | :---: |
| `TC-24` | GUI: Mở ảnh màu (`Format_RGB888`), bật/tắt *Xem ảnh xám* (`Format_Grayscale8`), bật nút Lưu/Báo cáo | **PASS** |
| `TC-25` | GUI: Mở ảnh hỏng hiện `QMessageBox.warning`, giữ trạng thái ban đầu | **PASS** |
| `TC-26` | GUI: Chạy cả 4 phương pháp nâng cao, kiểm tra Histogram, Bảng 1, Bảng 2 và `reset()` | **PASS** |
| `TC-27` | GUI: Otsu + chuyển 3 chế độ hiển thị + nạp Ground Truth khác kích thước tự resize & tính `IoU vs GT` | **PASS** |
| `TC-28` | GUI: `save_results()` xuất 9 tệp PNG đọc lại hợp lệ + `export_report()` xuất `.txt` đủ nội dung | **PASS** |
| `TC-29` | GUI: Batch Benchmark trên thư mục hỗn hợp (2 ảnh hợp lệ + 1 ảnh hỏng) qua `QThread` + xuất CSV 3 dòng | **PASS** |
| `TC-30` | GUI: Bấm Nâng cao / Otsu / Lưu / Báo cáo khi chưa mở ảnh → hiện `QMessageBox.information` an toàn | **PASS** |
| `TC-31` | PNG RGBA trong suốt (`A=0`, `RGB=(0,0,0)`) ghép nền trắng `[255,255,255]`, vùng đỏ giữ BGR `[0,0,255]` | **PASS** |
| `TC-32` | Kiểm chứng `create_diff_map`, `create_segmented_overlay`, `create_cutout` và `ZoomDialog` | **PASS** |
| `TC-33` | Hồi quy `BUG-01`: `r=[50,150] -> s=[10,210]`, `r_max == r_min`, `s_max < s_min`, `NaN` | **PASS** |
| `TC-34` | Hồi quy `BUG-03`: PNG RGBA (alpha `0`, `128`, `255`) nhất quán giữa OpenCV và Pillow (`max_diff <= 1`) | **PASS** |
| `TC-35` | Ảnh JPEG (`thiennhien.jpg`) và RGB PNG (`sample_test.png`) khớp tuyệt đối `cv2.IMREAD_COLOR` | **PASS** |
| `TC-36` | Hồi quy `BUG-02`: `requirements.txt` có `pillow>=` và chú thích `pillow-heif` | **PASS** |
| `TC-38` | Hồi quy `BUG-07`: `BatchBenchmarkWorker` chạy ngoài Main Thread, phát `progress`, hủy tác vụ an toàn | **PASS** |
| `TC-39` | Hồi quy `BUG-07`: `BatchAnalyticsDialog.run_compare_all()` chạy `CompareMethodsWorker`, trả 4 phương pháp, lưu PNG | **PASS** |
| `TC-40` | Hồi quy `BUG-07`: Lỗi phát sinh trong worker truyền qua signal `failed` → hiện `QMessageBox.critical` không crash | **PASS** |
| `TC-42` | Hồi quy `BUG-08`: `save_results()` hỏi xác nhận ghi đè (`No` giữ file cũ, `Yes` ghi đè) và hiện `warning` khi `cv2.imencode` thất bại | **PASS** |
| `TC-43` | Hồi quy `BUG-09`: `export_report()` mục 3 sinh nhận xét động khớp phương pháp thực tế (`Gamma`) và trạng thái Otsu | **PASS** |
| `TC-44` | Hồi quy `BUG-10`: ghi chi tiết nguyên nhân lỗi đọc ảnh vào log, cảnh báo Status Bar khi lỗi ghi file log, hỗ trợ nhánh `open` trên macOS | **PASS** |
| `TC-45` | Hồi quy `BUG-12`: mở ảnh đơn giữa lúc Batch đang chạy không bị signal trễ từ worker cũ ghi đè `batch_results` hay bật lại nút Export/Charts | **PASS** |

### 2.3. Kiểm chứng giao diện Windows thật (Real Desktop GUI)
Chạy trực tiếp trên Qt `windows` platform (`win.show()` + `app.exec()`) với **30 ảnh thật** tại `De13_BTL/assets/1-30` (thuật toán `CLAHE`) cùng bộ đo nhịp `QTimer(25ms)` trên Main UI Thread:
- **Kết quả:** `30/30` ảnh hoàn tất trong `3.08s`, `0` lỗi bỏ qua, nút `Hủy thống kê` và `batch_progress` hiển thị đúng lúc chạy.
- **Độ phản hồi giao diện:** `96` nhịp heartbeat trong `3.08s`, độ trễ tối đa `max_ui_gap_ms = 49.0 ms` (Main UI Thread phản hồi liên tục >20 Hz, không bị *Not Responding*).

---

## 3. Vòng đời Lỗi & Phân tích Nguyên nhân Gốc (Defect Lifecycle & RCA)

### 3.1. Các lỗi đã xử lý & kiểm chứng (11 lỗi — toàn bộ High, Medium & Functional Low)

| Mã lỗi | Mức độ | Vị trí (`main.py` / tệp) | Nguyên nhân gốc (RCA) | Cách khắc phục & Xác minh | Trạng thái |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **BUG-01** | **High** | `De13_BTL/main.py` (`contrast_stretch`) | Bảng tra `lut` kẹp ở `[0.0, 255.0]` thay vì `[out_low, out_high]`; thiếu kiểm tra mảng rỗng, giá trị không hữu hạn và `s_max < s_min`. | Đổi sang `float64`, `np.round(np.clip(scaled, out_low, out_high))`, validate đầu vào, giữ nguyên `high <= low` và auto mode. Xác minh qua `TC-12`, `TC-33`. | **CLOSED (PASS)** |
| **BUG-02** | **Medium** | `De13_BTL/requirements.txt` | `main.py` dùng `PIL` làm tầng fallback đọc ảnh và import động `pillow_heif`, nhưng `requirements.txt` chưa khai báo `pillow`. | Bổ sung `pillow>=10.0` và ghi chú tùy chọn `# pillow-heif>=0.16`, giữ nguyên phiên bản 4 gói cốt lõi. Xác minh qua `TC-36`. | **CLOSED (PASS)** |
| **BUG-03** | **Medium** | `De13_BTL/main.py` (`read_image_universal`) | Nhánh OpenCV dùng `IMREAD_COLOR` và nhánh Qt chuyển trực tiếp `Format_RGB888`, làm mất kênh Alpha trên ảnh PNG trong suốt và lệch so với nhánh Pillow. | Bỏ qua `IMREAD_UNCHANGED` với JPEG (`FF D8`); với ảnh 4 kênh BGRA/RGBA thực hiện alpha-composite lên nền trắng `(255,255,255)` đồng nhất trên cả 3 tầng. Xác minh qua `TC-31`, `TC-34`, `TC-35`. | **CLOSED (PASS)** |
| **BUG-04** | **Medium** | `De13_BTL/main.py` (`otsu_threshold_full`) | Không chặn ảnh rỗng (`total=0` sinh `NaN`); ảnh đồng nhất có `variance` toàn `0` nên `argmax` trả `T=0`, làm `(c > 0) * 255` đánh dấu 100% đối tượng. | Ảnh rỗng raise `ValueError`; ảnh đồng nhất `min == max = c` trả `T=c`, `mask=zeros`, `variance=zeros(256)` (0% đối tượng, không `NaN`). Giữ nguyên Otsu cho ảnh 2 lớp. Xác minh qua `TC-20`, `TC-37`. | **CLOSED (PASS)** |
| **BUG-05** | Low | `De13_BTL/main.py` (`compute_pair_quality_metrics`) | Ảnh đồng nhất (`std1=std2=0`) cho `cii = 0.0 / 1e-5 = 0.0`, lệch so với `1.0` ở cache ban đầu. | Trả `cii = 1.0` khi `std1 < 1e-5 and std2 < 1e-5`. Xác minh qua `TC-22`. | **CLOSED (PASS)** |
| **BUG-06** | Low | `De13_BTL/main.py` (`calculate_histogram`, `compute_pair_quality_metrics`, `compute_mask_metrics`) | Thiếu kiểm tra mảng rỗng `0×0` (gây `ZeroDivisionError`), ảnh 3 kênh (gộp 3 kênh) và lệch kích thước. | Bổ sung guard `None`/`size == 0`/`ndim != 2`/`shape != shape` kèm thông báo `ValueError` rõ ràng. Xác minh qua `TC-41`. | **CLOSED (PASS)** |
| **BUG-07** | **Medium** | `De13_BTL/main.py` (`BatchBenchmarkWorker`, `CompareMethodsWorker`) | `run_batch_benchmark()` và `_compare_all_methods_on_folder()` chạy đồng bộ trên Main UI Thread, thiếu nút hủy và không báo số tệp hỏng bị bỏ qua. | Tách sang `QThread` + Signal/Slot, thêm nút **Hủy thống kê / Hủy so sánh**, đếm `skipped`, dừng luồng an toàn trong `closeEvent()`. Xác minh qua `TC-29`, `TC-38..40` & Real Windows GUI (`max_ui_gap_ms = 50.3 ms`). | **CLOSED (PASS)** |
| **BUG-08** | Low | `De13_BTL/main.py` (`save_results`) | Ghi đè im lặng `01_anh_goc.png`...`09_...png` không hỏi xác nhận; không đếm riêng tệp mã hóa PNG thất bại. | Kiểm tra trùng tên → hỏi xác nhận `QMessageBox.question`; đếm chính xác `saved_count` & báo `QMessageBox.warning` nếu có tệp `imencode` lỗi. Xác minh qua `TC-42`. | **CLOSED (PASS)** |
| **BUG-09** | Low | `De13_BTL/main.py` (`export_report`) | Mục 3 báo cáo `.txt` in nhận xét cố định bất kể phương pháp hay kết quả thực tế. | Sinh nhận xét động theo `self.method_used`, kết luận `verdict` ($\Delta Q$, CII, SSIM, AMBE), Otsu và Ground Truth. Xác minh qua `TC-43`. | **CLOSED (PASS)** |
| **BUG-10** | Low | `De13_BTL/main.py` (`read_image_universal`, `log`, `open_log_directory`) | Nuốt ngoại lệ đọc ảnh & ghi log im lặng; thiếu nhánh `open` cho macOS (`darwin`). | Lưu lỗi đọc ảnh theo thread-local (`get_last_image_read_error()`) để ghi vào log; cảnh báo Status Bar nếu ghi log lỗi; bổ sung nhánh `darwin -> ["open", ...]`. Xác minh qua `TC-44`. | **CLOSED (PASS)** |
| **BUG-12** | **Medium** | `De13_BTL/main.py` (`load_image`, `_on_batch_*`) | Mở ảnh đơn giữa lúc Batch đang chạy khiến signal `finished_ok` trễ từ worker vừa hủy ghi đè lại `batch_results` và bật lại nút Export/Charts dù `batch_folder = None`. | Bổ sung `_batch_session_id` tăng mỗi phiên; bỏ qua mọi signal trễ nếu `session_id != self._batch_session_id` hoặc `batch_folder is None`. Xác minh qua `TC-45` & probe 100 ảnh. | **CLOSED (PASS)** |

### 3.2. Hạng mục kiến trúc còn lại trong Backlog (không phải lỗi chức năng)

| Mã | Mức độ | Vị trí | Mô tả ngắn | Hướng xử lý dự kiến |
| :--- | :---: | :--- | :--- | :--- |
| **BUG-11** | Low (Maintainability) | `main.py` | Kiến trúc đơn tệp lớn (`~4.500` dòng) kèm một vài mã/import thừa (`DATASET_100_DIR`, `generate_diverse_100_dataset`, CSS `#btnOpen`). | Tách module (`core/`, `ui/`, `workers/`) và dọn dead code khi tái cấu trúc phiên bản lớn tiếp theo. |

---

## 4. Giới hạn Kiểm thử & Hướng Hoàn thiện

1. **Môi trường hệ điều hành:** Toàn bộ kiểm thử tự động và giao diện thật được thực hiện trên **Windows**; chưa kiểm thử thực tế trên Linux hoặc macOS.
2. **Cài đặt sạch từ đầu & định dạng HEIC:** Chưa tạo môi trường ảo trống hoàn toàn để chạy `pip install -r De13_BTL/requirements.txt` qua mạng và chưa kiểm thử thực tế tệp `.heic`/`.heif` (vì `.venv` chưa cài gói tùy chọn `pillow-heif`).
3. **Kiểm thử tải nặng & thao tác chuột thủ công (Manual UAT):** Chưa stress-test trên thư mục hàng nghìn ảnh độ phân giải 4K+ và chưa kiểm thử bấm nút hủy bằng chuột trực tiếp trong `BatchAnalyticsDialog` trên màn hình HiDPI 125%–150%.
4. **Đóng gói & CI:** Chưa cấu hình GitHub Actions chạy `unittest` tự động và chưa đóng gói tệp thực thi `.exe` (PyInstaller).

