# Báo cáo Sửa Lỗi Đợt 2 (Bug Fix Report 02) — BUG-04 & BUG-07

- **Dự án:** Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (`De13_BTL`)
- **Tham chiếu:** `De13_BTL/PROJECT_AUDIT.md`, `De13_BTL/BUG_FIX_REPORT.md`
- **Ngày thực hiện:** `2026-12-05`
- **Môi trường kiểm chứng:** Windows, Python `3.12.9` (`.venv`), `PySide6 6.12.0`, `opencv-python 5.0.0.93`, `numpy 2.5.4`, `matplotlib 3.11.2`, `pillow 13.0.0`.

---

## 1. Danh sách lỗi đã sửa trong đợt này

| Mã lỗi | Mức độ | Tên lỗi | Trạng thái sau sửa |
| :--- | :--- | :--- | :--- |
| **BUG-04** | Medium | `otsu_threshold_full()` chia cho `0` / sinh `NaN` với ảnh rỗng và trả mặt nạ 100% trắng với ảnh đồng nhất màu (`min == max > 0`) | **Đã sửa & Đã kiểm chứng PASS** |
| **BUG-07** | Medium | `run_batch_benchmark()` và `_compare_all_methods_on_folder()` chạy đồng bộ trên Main UI Thread, làm chặn giao diện, chưa có nút hủy và bỏ qua tệp lỗi không báo cáo | **Đã sửa & Đã kiểm chứng PASS (cả headless & real Windows GUI)** |

---

## 2. Nguyên nhân gốc (Root Cause Analysis)

### BUG-04 — `otsu_threshold_full()`
- Trước khi sửa (`De13_BTL/main.py:341-363`):
  1. Không kiểm tra `gray_image is None or gray_image.size == 0`: phép tính `probability = hist_f / total` chia cho `0.0`, phát sinh `RuntimeWarning` và tạo `NaN` xuyên suốt `omega`, `mu`.
  2. Không kiểm tra trường hợp ảnh đồng nhất (`min == max = c`): mẫu số $\omega_0(t)(1 - \omega_0(t)) = 0$ tại mọi ngưỡng $t \in [0, 255]$, mảng `variance` toàn `0.0`, khiến `np.argmax(variance)` luôn trả về `threshold = 0`. Với ảnh đồng nhất có $c > 0$ (ví dụ `128` hoặc `255`), biểu thức `(gray_image > 0) * 255` đánh dấu **100% điểm ảnh là đối tượng (255)** dù ảnh hoàn toàn phẳng, không có đối tượng tách biệt khỏi nền.

### BUG-07 — Batch Processing chặn Main UI Thread
- Trước khi sửa (`run_batch_benchmark()` và `BatchAnalyticsDialog.run_compare_all()`):
  1. `run_batch_benchmark()` mở `ThreadPoolExecutor` và duyệt `for ... in pool.map(...)` **trực tiếp trên Main UI Thread**, chỉ gọi `QApplication.processEvents()` sau mỗi 10 ảnh. Khi ảnh kích thước lớn hoặc xử lý kéo dài, luồng sự kiện Qt bị chặn giữa các nhịp.
  2. `BatchAnalyticsDialog.run_compare_all()` gọi `self.compare_callback()` (`_compare_all_methods_on_folder()`) hoàn toàn đồng bộ trên Main UI Thread trong suốt cả 4 lượt (HE, Kéo giãn, CLAHE, Gamma), không có tiến độ và không có khả năng hủy.
  3. Không ghi nhận số tệp ảnh hỏng bị bỏ qua (`skipped`) và chưa có cơ chế dọn dẹp luồng an toàn khi đóng cửa sổ (`closeEvent`).

---

## 3. Tệp và vị trí mã nguồn thay đổi

| Tệp đã thay đổi | Vị trí dòng | Phạm vi thay đổi |
| :--- | :--- | :--- |
| `De13_BTL/main.py` | Dòng `5–13` | Bổ sung `import threading`, `as_completed` (từ `concurrent.futures`), và `QThread` (từ `PySide6.QtCore`). |
| `De13_BTL/main.py` | Dòng `342–379` (`otsu_threshold_full`) | Thêm guard xử lý riêng ảnh rỗng (`ValueError`) và ảnh đồng nhất `min == max`; giữ nguyên 100% công thức Otsu cho ảnh đa mức xám. |
| `De13_BTL/main.py` | Dòng `1147–1281` (`BatchBenchmarkWorker`, `CompareMethodsWorker`) | Bổ sung 2 lớp worker `QThread` phát signal (`progress`, `finished_ok`, `failed`), hỗ trợ hủy hợp tác (`cancel()` + `threading.Event` + `requestInterruption()` + `shutdown(cancel_futures=True)`), không đụng tới widget từ worker thread. |
| `De13_BTL/main.py` | Dòng `1283–1572` (`BatchAnalyticsDialog`) | Nâng cấp `run_compare_all()` chạy bất đồng bộ qua `CompareMethodsWorker`, thêm thanh tiến độ `compare_progress`, nút `Hủy so sánh`, các slot cập nhật UI trên Main Thread và `closeEvent()` dừng luồng an toàn. |
| `De13_BTL/main.py` | Dòng `1773–1775`, `2305–2325`, `3081–3086`, `3242–3247` | Thêm trạng thái `self._batch_worker`, nút `Hủy thống kê` (`btn_cancel_batch`) cạnh `batch_progress`, và xử lý dừng worker an toàn trong `closeEvent()` / `load_image()`. |
| `De13_BTL/main.py` | Dòng `3745–3936` (`run_batch_benchmark`, `cancel_batch_benchmark`, `_on_batch_*`, `_build_compare_configs`, `_compare_all_methods_on_folder`, `open_batch_analytics`) | Chuyển `run_batch_benchmark()` sang mô hình `QThread` + Signal/Slot, báo cáo tiến độ/hoàn thành/hủy/lỗi/số ảnh bỏ qua (`skipped`), truyền `compare_config_provider` cho `BatchAnalyticsDialog`, giữ nguyên xuất CSV và biểu đồ PNG. |
| `De13_BTL/tests/test_app.py` | Dòng `12–16`, `244–290`, `477–505`, `597–716` | Cập nhật đặc tả `test_tc20` sau khi sửa BUG-04, bổ sung `_wait_for_worker()` cho `test_tc29` (giữ nguyên mọi assertion cũ), và thêm 4 test hồi quy mới (`test_tc37` – `test_tc40`). |

---

## 4. Cách khắc phục & Quyết định thiết kế

### 4.1. Đặc tả hành vi BUG-04 cho ảnh rỗng và ảnh đồng nhất
- **Ảnh rỗng (`None` hoặc `size == 0`):** `raise ValueError("gray_image phải là mảng NumPy không rỗng.")` — nhất quán với `contrast_stretch()`, chặn hoàn toàn phép chia cho `0` và `NaN`.
- **Ảnh đồng nhất (`min_val == max_val = c`):**
  - *Cơ sở toán học:* Ảnh đồng nhất chỉ có đúng 1 lớp cường độ sáng ($c \in [0, 255]$), không tồn tại 2 lớp đối tượng/nền nên phương sai giữa 2 lớp $\sigma_B^2(t) = 0$ với mọi $t$.
  - *Hành vi chuẩn hóa:* Trả về `(threshold = c, mask = zeros(shape, uint8), variance = zeros(256, float64))`.
  - *Tính nhất quán:* Mọi ảnh đồng nhất — dù toàn đen (`0`), toàn xám (`128`) hay toàn trắng (`255`) — đều thỏa mãn đồng nhất biểu thức `(gray_image > threshold)` ra **mặt nạ toàn `0` (0% đối tượng)** và ngưỡng `T = c` phản ánh đúng mức xám thực tế của ảnh, đồng thời `variance` toàn `0.0` hữu hạn (không `NaN`).
- **Ảnh 2 lớp / đa mức xám (`min_val < max_val`):** Chạy nguyên vẹn công thức phương sai giữa 2 lớp Otsu hiện có, không thay đổi kết quả.

### 4.2. Kiến trúc bất đồng bộ cho BUG-07 (`QThread` + Signal/Slot)
- **Lựa chọn `QThread` kết hợp `ThreadPoolExecutor` bên trong worker:**
  - `QThread` phù hợp trực tiếp với `PySide6 6.12.0` và kiến trúc đơn tệp hiện tại, cho phép gắn `Signal` trực tiếp trên worker, kiểm soát vòng đời bằng `isRunning()`, `requestInterruption()`, `wait(3000)` trong `closeEvent()`, và tự giải phóng qua `finished -> deleteLater()`.
  - Bên trong `QThread.run()`, vẫn giữ `ThreadPoolExecutor` (tận dụng đa nhân CPU khi NumPy/OpenCV nhả GIL) nhưng điều phối bằng `as_completed(futures)` để phát `progress` liên tục và hỗ trợ hủy ngay qua `executor.shutdown(wait=not cancelled, cancel_futures=cancelled)`.
- **Quy tắc an toàn luồng UI:**
  - Toàn bộ giá trị từ widget (`combo_method`, `sp_rmin..sp_smax`, `sp_clip`, `sp_tile`, `sp_gamma`, `chk_batch_auto`) được đọc sẵn trên **Main UI Thread** trước khi `worker.start()`.
  - Worker **không bao giờ** truy cập hay cập nhật widget; mọi thay đổi UI (`batch_progress`, `table_batch`, KPI cards, nút bấm, `statusBar`, `log`, `QMessageBox`) diễn ra 100% trong các slot kết nối trên Main UI Thread.
- **Bảo toàn chức năng cũ:**
  - Xuất CSV (`export_batch_csv()`), biểu đồ thống kê (`BatchAnalyticsDialog`), so sánh 4 phương pháp, lưu biểu đồ PNG 200 DPI, lọc bảng và nhấp đúp xem ảnh trong Bảng 3 vẫn hoạt động đầy đủ.

---

## 5. Kết quả Kiểm thử (Trước và Sau khi sửa)

### 5.1. Bộ kiểm thử tự động `unittest` (`QT_QPA_PLATFORM=offscreen`)
Lệnh thực thi:
```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
```

| Thời điểm chạy | Tổng số test | PASS | FAIL | Thời gian | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Trước đợt sửa 2 (sau BUG-01..03) | `36` | `36` | `0` | `11.745s` | `TC-20` lúc này vẫn là probe ghi nhận lỗi BUG-04 (`T=0`, 100% trắng) |
| Lần chạy 1 sau sửa BUG-04 & BUG-07 | `40` | `39` | `1` | `18.353s` | `TC-38` fail do gọi `btn_cancel_batch.isVisible()` khi cửa sổ chưa `.show()` trong chế độ offscreen (`isHidden()` mới là kiểm tra cờ ẩn/hiện chính xác khi top-level chưa show) |
| **Lần chạy cuối cùng (xác nhận)** | **`40`** | **`40`** | **`0`** | **`16.695s`** | **Toàn bộ 40/40 PASS** |

### 5.2. Chi tiết các Test Case mới / cập nhật cho BUG-04 & BUG-07

| Mã Test | Mục tiêu kiểm chứng | Kết quả thực tế |
| :--- | :--- | :---: |
| `TC-20` *(cập nhật từ probe)* | Ảnh đồng nhất `128` trả `T=128`, `mask` toàn `0`, `var` toàn `0.0` hữu hạn | **PASS** |
| `TC-37` *(mới — BUG-04)* | Ảnh toàn đen (`T=0`, mask=0), toàn trắng (`T=255`, mask=0), đồng nhất `128` (`T=128`, mask=0), ảnh rỗng `0×0` & `None` (`ValueError`, không chia cho 0/NaN), ảnh bimodal `30` vs `220` tách đúng 100% vùng sáng | **PASS** |
| `TC-29` *(giữ nguyên assertions + chờ QThread)* | Batch thư mục hỗn hợp (2 ảnh hợp lệ + 1 ảnh hỏng) chạy qua `QThread`, xuất CSV đủ 3 dòng, bật nút Xuất CSV & Biểu đồ | **PASS** |
| `TC-38` *(mới — BUG-07)* | Chứng minh `BatchBenchmarkWorker` chạy trên thread khác Main UI Thread (`worker_tid != main_tid`), phát `progress` signal, và hủy tác vụ an toàn (`cancel_batch_benchmark`) cập nhật trạng thái `"Đã hủy"` | **PASS** |
| `TC-39` *(mới — BUG-07)* | `BatchAnalyticsDialog.run_compare_all()` chạy bất đồng bộ qua `CompareMethodsWorker`, trả đủ 4 phương pháp, vẽ biểu đồ và xuất tệp PNG thành công | **PASS** |
| `TC-40` *(mới — BUG-07)* | Giả lập exception trong worker → phát signal `failed`, gọi `_on_batch_failed`, khôi phục trạng thái nút, hiển thị `QMessageBox.critical` không crash | **PASS** |

### 5.3. Kiểm thử Batch Processing trên Giao diện Thật (Real Windows GUI)
Chạy trực tiếp trên nền tảng Qt `windows` (hiển thị cửa sổ thật `win.show()`, chạy vòng lặp `app.exec()`) với bộ **30 ảnh thật** tại `De13_BTL/assets/1-30` (thuật toán `CLAHE`), đồng thời đặt bộ đếm nhịp `QTimer(25ms)` trên Main UI Thread để đo độ phản hồi giao diện:

- **Qt platform:** `windows` (giao diện desktop thật, không dùng `offscreen`)
- **Trạng thái khi đang chạy:** `worker_running = True`, `prog_visible = True`, `btn_cancel_visible = True`
- **Kết quả xử lý:** `count = 30`, `skipped = 0`, `cancelled = False`, `elapsed_s = 3.08s`
- **Bằng chứng không chặn Main UI Thread:** `ui_heartbeat_ticks = 96` nhịp trong `3.08s`, độ trễ tối đa giữa 2 nhịp UI **`max_ui_gap_ms = 49.0 ms`** (Main UI Thread phản hồi liên tục ở >20 Hz suốt quá trình xử lý batch)
- **Trạng thái sau hoàn tất:** `btn_export_enabled = True`, `btn_charts_enabled = True`

---

## 6. Giới hạn Kiểm thử & Lỗi mức thấp còn tồn tại

### Giới hạn kiểm thử
1. **Chưa stress-test trên tập ảnh rất lớn (hàng nghìn ảnh 4K+):** mới kiểm chứng thực tế trên giao diện thật với 30 ảnh (`assets/1-30`) và kiểm thử tự động trên 3–6 ảnh; cần thử nghiệm thêm về mức tiêu thụ RAM khi kết quả batch vượt vài nghìn ảnh.
2. **Chưa kiểm thử bấm nút Hủy bằng chuột trực tiếp trong `BatchAnalyticsDialog` trên giao diện thật:** chức năng hủy đã được kiểm chứng tự động ở `BatchBenchmarkWorker` (`TC-38`) và đường dẫn dừng luồng trong `CompareMethodsWorker` / `closeEvent` đã được cài đặt, nhưng thao tác bấm chuột hủy giữa chừng trong hộp thoại biểu đồ chưa test thủ công bằng mắt.
3. **Chưa kiểm thử trên Linux / macOS:** toàn bộ kiểm thử thực hiện trên Windows.

### Lỗi mức thấp còn lại ngoài phạm vi đợt 1 & đợt 2
Theo `De13_BTL/PROJECT_AUDIT.md`, các mục mức **Low** sau vẫn chưa sửa (`BUG-05`, `BUG-06` phần `compute_mask_metrics`/`calculate_histogram`, `BUG-08`, `BUG-09`, `BUG-10`, `BUG-11`). Do đó dự án đã xử lý xong toàn bộ các lỗi mức **High** (`BUG-01`) và **Medium** (`BUG-02`, `BUG-03`, `BUG-04`, `BUG-07`), nhưng vẫn còn các hạng mục cải tiến/lỗi mức Low cho các vòng bảo trì tiếp theo.

