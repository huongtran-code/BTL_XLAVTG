# Báo cáo Kiểm định Hệ thống, Kiểm thử & Bảo trì (Project Audit & Maintenance Report)

- **Dự án:** Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (`De13_BTL`)
- **Mã nguồn chính:** `De13_BTL/main.py` (`4.304` dòng) | **Bộ kiểm thử:** `De13_BTL/tests/test_app.py` (`40` test cases)
- **Môi trường kiểm chứng thực tế:** Windows, Python `3.12.9` (`.venv`), `PySide6 6.12.0`, `opencv-python 5.0.0.93`, `numpy 2.5.4`, `matplotlib 3.11.2`, `pillow 13.0.0`.
- **Cập nhật lần cuối:** `2026-12-06` (hợp nhất từ khảo sát ban đầu, ma trận test cases và 2 đợt xử lý lỗi ưu tiên `BUG-01..04`, `BUG-07`).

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
| **Sau Đợt sửa 2 (`BUG-04`, `BUG-07`) — Hiện hành** | `unittest discover -s De13_BTL/tests -v` (`offscreen`) | **`40`** | **`40`** | **`0`** | **`16.695s`** | Bổ sung hồi quy `TC-37..40` |

### 2.2. Ma trận 40 Test Cases hiện hành (`De13_BTL/tests/test_app.py`)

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
| `TC-22` | Ảnh màu `1×1` chạy đủ 4 phương pháp & thống kê không crash *(ghi nhận `CII=0.0` — BUG-05)* | **PASS** |
| `TC-23` | Mảng rỗng `0×0` truyền vào `contrast_stretch()` raise `ValueError` | **PASS** |
| `TC-37` | Bộ biên đầy đủ cho Otsu: ảnh toàn đen (`T=0`), toàn trắng (`T=255`), đồng nhất `128` (`T=128`), mảng rỗng & `None` (`ValueError`, không `NaN`), ảnh 2 vùng sáng tối `30` vs `220` tách đúng 100% | **PASS** |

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

### 2.3. Kiểm chứng giao diện Windows thật (Real Desktop GUI)
Chạy trực tiếp trên Qt `windows` platform (`win.show()` + `app.exec()`) với **30 ảnh thật** tại `De13_BTL/assets/1-30` (thuật toán `CLAHE`) cùng bộ đo nhịp `QTimer(25ms)` trên Main UI Thread:
- **Kết quả:** `30/30` ảnh hoàn tất trong `3.08s`, `0` lỗi bỏ qua, nút `Hủy thống kê` và `batch_progress` hiển thị đúng lúc chạy.
- **Độ phản hồi giao diện:** `96` nhịp heartbeat trong `3.08s`, độ trễ tối đa `max_ui_gap_ms = 49.0 ms` (Main UI Thread phản hồi liên tục >20 Hz, không bị *Not Responding*).

---

## 3. Vòng đời Lỗi & Phân tích Nguyên nhân Gốc (Defect Lifecycle & RCA)

### 3.1. Các lỗi đã xử lý & kiểm chứng (5/5 lỗi High & Medium)

| Mã lỗi | Mức độ | Vị trí (`main.py` / tệp) | Nguyên nhân gốc (RCA) | Cách khắc phục & Xác minh | Trạng thái |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **BUG-01** | **High** | `De13_BTL/main.py:174-202` (`contrast_stretch`) | Bảng tra `lut` kẹp ở `[0.0, 255.0]` thay vì `[out_low, out_high]`; thiếu kiểm tra mảng rỗng, giá trị không hữu hạn và `s_max < s_min`. | Đổi sang `float64`, `np.round(np.clip(scaled, out_low, out_high))`, validate đầu vào, giữ nguyên `high <= low` và auto mode. Xác minh qua `TC-12`, `TC-33`. | **CLOSED (PASS)** |
| **BUG-02** | **Medium** | `De13_BTL/requirements.txt` | `main.py` dùng `PIL` làm tầng fallback đọc ảnh và import động `pillow_heif`, nhưng `requirements.txt` chưa khai báo `pillow`. | Bổ sung `pillow>=10.0` và ghi chú tùy chọn `# pillow-heif>=0.16`, giữ nguyên phiên bản 4 gói cốt lõi. Xác minh qua `TC-36`. | **CLOSED (PASS)** |
| **BUG-03** | **Medium** | `De13_BTL/main.py:74-156` (`read_image_universal`) | Nhánh OpenCV dùng `IMREAD_COLOR` và nhánh Qt chuyển trực tiếp `Format_RGB888`, làm mất kênh Alpha trên ảnh PNG trong suốt và lệch so với nhánh Pillow. | Bỏ qua `IMREAD_UNCHANGED` với JPEG (`FF D8`); với ảnh 4 kênh BGRA/RGBA thực hiện alpha-composite lên nền trắng `(255,255,255)` đồng nhất trên cả 3 tầng. Xác minh qua `TC-31`, `TC-34`, `TC-35`. | **CLOSED (PASS)** |
| **BUG-04** | **Medium** | `De13_BTL/main.py:342-379` (`otsu_threshold_full`) | Không chặn ảnh rỗng (`total=0` sinh `NaN`); ảnh đồng nhất có `variance` toàn `0` nên `argmax` trả `T=0`, làm `(c > 0) * 255` đánh dấu 100% đối tượng. | Ảnh rỗng raise `ValueError`; ảnh đồng nhất `min == max = c` trả `T=c`, `mask=zeros`, `variance=zeros(256)` (0% đối tượng, không `NaN`). Giữ nguyên Otsu cho ảnh 2 lớp. Xác minh qua `TC-20`, `TC-37`. | **CLOSED (PASS)** |
| **BUG-07** | **Medium** | `De13_BTL/main.py:1147-1572`, `:3745-3936` | `run_batch_benchmark()` và `_compare_all_methods_on_folder()` chạy đồng bộ trên Main UI Thread, gây nguy cơ treo giao diện, thiếu nút hủy và không báo số tệp hỏng bị bỏ qua. | Xây dựng `BatchBenchmarkWorker(QThread)` & `CompareMethodsWorker(QThread)` kết hợp `ThreadPoolExecutor` + Signal/Slot, thêm nút **Hủy thống kê / Hủy so sánh**, đếm `skipped`, dừng luồng an toàn trong `closeEvent()`. Xác minh qua `TC-29`, `TC-38..40` & Real Windows GUI. | **CLOSED (PASS)** |

### 3.2. Các hạng mục mức Low còn lại trong Backlog (chưa sửa)

| Mã lỗi | Mức độ | Vị trí | Mô tả ngắn | Hướng xử lý dự kiến |
| :--- | :---: | :--- | :--- | :--- |
| **BUG-05** | Low | `main.py` (`compute_pair_quality_metrics`) | Với ảnh đồng nhất (`std == 0`), trả `cii = 0.0` (chưa khớp `1.0` ở cache ban đầu). | Trả `cii = 1.0` khi cả `std1` và `std2 < 1e-5`. |
| **BUG-06** | Low | `main.py` (`compute_mask_metrics`, `calculate_histogram`) | `compute_mask_metrics` chưa chặn mảng rỗng `0×0`; `calculate_histogram` không cảnh báo nếu truyền trực tiếp mảng 3 kênh. | Bổ sung guard `size == 0` / `ndim == 2`. |
| **BUG-08** | Low | `main.py` (`save_results`) | Tự động ghi đè 4–9 tệp PNG cố định trong thư mục đích; chưa kiểm tra từng cờ `ok` của `cv2.imencode`. | Hỏi xác nhận ghi đè hoặc tạo thư mục theo timestamp; đếm số tệp ghi thành công thực tế. |
| **BUG-09** | Low | `main.py` (`export_report`) | Mục 3 (*Kết luận & nhận xét học thuật*) trong báo cáo `.txt` đang in văn bản tĩnh. | Sinh kết luận động theo `method_used`, `verdict` và `otsu`. |
| **BUG-10** | Low | `main.py` (`read_image_universal`, `log`, `open_log_directory`) | Ngoại lệ đọc ảnh / ghi log bị nuốt im lặng; `open_log_directory()` chưa có nhánh `open` cho macOS (`darwin`). | Ghi lý do lỗi vào logger/status bar; thêm nhánh `sys.platform == "darwin"`. |
| **BUG-11** | Low | `main.py` | Một số mã thừa (`DATASET_100_DIR`, `generate_diverse_100_dataset`, CSS `#btnOpen`, một vài import Qt không dùng) và kiến trúc đơn tệp lớn. | Tách module (`core/`, `ui/`, `workers/`) và dọn dead code ở phiên bản refactor tiếp theo. |

---

## 4. Giới hạn Kiểm thử & Hướng Hoàn thiện

1. **Môi trường hệ điều hành:** Toàn bộ kiểm thử tự động và giao diện thật được thực hiện trên **Windows**; chưa kiểm thử thực tế trên Linux hoặc macOS.
2. **Cài đặt sạch từ đầu & định dạng HEIC:** Chưa tạo môi trường ảo trống hoàn toàn để chạy `pip install -r De13_BTL/requirements.txt` qua mạng và chưa kiểm thử thực tế tệp `.heic`/`.heif` (vì `.venv` chưa cài gói tùy chọn `pillow-heif`).
3. **Kiểm thử tải nặng & thao tác chuột thủ công (Manual UAT):** Chưa stress-test trên thư mục hàng nghìn ảnh độ phân giải 4K+ và chưa kiểm thử bấm nút hủy bằng chuột trực tiếp trong `BatchAnalyticsDialog` trên màn hình HiDPI 125%–150%.
4. **Đóng gói & CI:** Chưa cấu hình GitHub Actions chạy `unittest` tự động và chưa đóng gói tệp thực thi `.exe` (PyInstaller).

