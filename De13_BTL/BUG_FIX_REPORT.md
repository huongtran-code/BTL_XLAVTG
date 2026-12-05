# Báo cáo Sửa Lỗi Ưu tiên (Bug Fix Report) — ImageLab (Đề tài 13)

- **Dự án:** Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (`De13_BTL`)
- **Tham chiếu kiểm toán:** `De13_BTL/PROJECT_AUDIT.md`
- **Ngày thực hiện:** `2026-12-05`
- **Môi trường kiểm chứng:** Windows, Python `3.12.9` (`.venv`), `PySide6 6.12.0`, `opencv-python 5.0.0.93`, `numpy 2.5.4`, `matplotlib 3.11.2`, `pillow 13.0.0`, chạy ở chế độ `QT_QPA_PLATFORM=offscreen`.
- **Trạng thái Git trước khi sửa:** `De13_BTL/main.py` và `De13_BTL/requirements.txt` nguyên vẹn ở `HEAD` (có thể hoàn tác tức thời bằng `git checkout -- De13_BTL/main.py De13_BTL/requirements.txt`).

---

## 1. Danh sách lỗi đã sửa

| Mã lỗi | Mức độ | Tên lỗi | Trạng thái sau sửa |
| :--- | :--- | :--- | :--- |
| **BUG-01** | High | Kéo giãn tương phản (`contrast_stretch`) kẹp sai biên đầu ra `[s_min, s_max]` và thiếu kiểm tra hợp lệ tham số đầu vào | **Đã sửa & Đã kiểm chứng PASS** |
| **BUG-02** | Medium | `requirements.txt` thiếu thư viện `pillow` và chưa ghi chú thư viện tùy chọn `pillow-heif` | **Đã sửa & Đã kiểm chứng PASS** |
| **BUG-03** | Medium | `read_image_universal()` bỏ qua kênh Alpha trên nhánh OpenCV (và Qt fallback), gây lệch hiển thị ảnh PNG trong suốt so với nhánh Pillow | **Đã sửa & Đã kiểm chứng PASS** |

---

## 2. Nguyên nhân gốc (Root Cause Analysis)

### BUG-01 — `contrast_stretch()`
- Dòng 160 cũ trong `De13_BTL/main.py` thực hiện:
  ```python
  lut = np.clip((levels - low) * (out_high - out_low) / (high - low) + out_low, 0.0, 255.0).astype(np.uint8)
  ```
- Hàm kẹp kết quả vào `[0.0, 255.0]` thay vì `[out_low, out_high]` (`[s_min, s_max]`). Do đó, với các pixel có mức xám $r < r_{\min}$ hoặc $r > r_{\max}$ khi người dùng chọn khoảng đầu ra hẹp (ví dụ `[10, 210]`), giá trị sau nội suy bị kẹp về `0` và `255` thay vì `10` và `210`.
- Ngoài ra, hàm chưa kiểm tra `gray_image is None or gray_image.size == 0`, chưa kiểm tra tham số không hữu hạn (`NaN`/`Inf`), và chưa chặn trường hợp `s_max < s_min`; việc ép kiểu `.astype(np.uint8)` trực tiếp từ `float32` không qua `np.round()` có thể gây sai lệch cắt cụt 1 mức xám.

### BUG-02 — `requirements.txt`
- `De13_BTL/main.py` (dòng 29–37) import `PIL` (`Image`, `ImageOps`) làm nhánh fallback đọc ảnh đa định dạng (GIF, ICO, TGA, PCX, DDS, PSD, QOI, CMYK, 16-bit, `exif_transpose`) và import động tùy chọn `pillow_heif` cho ảnh HEIC/HEIF.
- Tuy nhiên, `De13_BTL/requirements.txt` chỉ khai báo `numpy`, `opencv-python`, `PySide6`, `matplotlib` (thiếu `pillow` và chưa chú thích `pillow-heif`), dẫn tới việc cài đặt sạch trên máy mới sẽ thiếu nhánh fallback Pillow.

### BUG-03 — `read_image_universal()` với ảnh PNG có kênh Alpha
- Nhánh 1 (OpenCV) gọi `cv2.imdecode(raw, cv2.IMREAD_COLOR)`, cờ này loại bỏ hoàn toàn kênh Alpha và giữ nguyên giá trị RGB ẩn dưới các pixel trong suốt (thường là `[0, 0, 0]` hoặc màu rác ẩn), trong khi nhánh 2 (Pillow) ghép ảnh có kênh Alpha lên nền trắng `(255, 255, 255)` bằng `PILImage.alpha_composite`.
- Nhánh 3 (`QImage`) cũng chuyển trực tiếp sang `Format_RGB888` mà không alpha-composite trên nền trắng.
- Kết quả: cùng một ảnh PNG RGBA nhưng nhánh OpenCV cho nền đen `[0, 0, 0]` (hoặc màu RGB ẩn), không nhất quán với nhánh Pillow `[255, 255, 255]`.

---

## 3. Tệp và vị trí mã nguồn thay đổi

Chỉ sửa đúng **3 tệp** (không thay đổi giao diện, không xóa chức năng, không viết lại toàn bộ `main.py`):

| Tệp đã thay đổi | Vị trí dòng | Phạm vi thay đổi |
| :--- | :--- | :--- |
| `De13_BTL/main.py` | Dòng `74–103` (`read_image_universal` — nhánh OpenCV) | Kiểm tra kênh Alpha bằng `cv2.IMREAD_UNCHANGED` cho ảnh không phải JPEG (`FF D8`), alpha-composite 4 kênh BGRA (hỗ trợ cả `uint8` và `uint16`) lên nền trắng `(255, 255, 255)`. Ảnh JPEG và ảnh 3 kênh RGB/ảnh xám giữ nguyên nhánh `cv2.IMREAD_COLOR`. |
| `De13_BTL/main.py` | Dòng `127–155` (`read_image_universal` — nhánh Qt QImage) | Bổ sung xử lý `qim.hasAlphaChannel()` ghép nền trắng nhất quán với OpenCV và Pillow. |
| `De13_BTL/main.py` | Dòng `174–202` (`contrast_stretch`) | Kiểm tra mảng rỗng/None, kiểm tra hữu hạn (`np.isfinite`), kiểm tra `s_max >= s_min`, giữ nguyên xử lý `high <= low` (gồm `r_max == r_min` và ảnh đồng nhất trả về `gray_image.copy()`), tính LUT bằng `float64` + `np.round(np.clip(scaled, out_low, out_high))`. |
| `De13_BTL/requirements.txt` | Dòng `5–8` | Bổ sung `pillow>=10.0` và ghi chú tùy chọn `# pillow-heif>=0.16`, giữ nguyên ràng buộc phiên bản của 4 thư viện hiện có. |
| `De13_BTL/tests/test_app.py` | Dòng `470–530` | Cập nhật `test_tc31` từ probe lỗi cũ sang kiểm chứng hành vi đã sửa (nền trắng `[255, 255, 255]`), đồng thời bổ sung 4 test case hồi quy mới (`test_tc33` – `test_tc36`). Không xóa hoặc làm yếu bất kỳ test case chức năng nào. |

---

## 4. Cách khắc phục chi tiết

1. **BUG-01 (`contrast_stretch`):**
   - Kiểm tra `gray_image is None or gray_image.size == 0` → `raise ValueError(...)`.
   - Kiểm tra `np.isfinite` cho `low`, `high`, `s_min`, `s_max` và `out_high >= out_low` → `raise ValueError(...)` nếu sai.
   - Giữ nguyên `if high <= low: return gray_image.copy()` để bảo toàn trường hợp ảnh đồng nhất và `r_max == r_min`.
   - Đổi biểu thức LUT thành:
     ```python
     levels = np.arange(256, dtype=np.float64)
     scaled = (levels - low) * (out_high - out_low) / (high - low) + out_low
     lut = np.round(np.clip(scaled, out_low, out_high)).astype(np.uint8)
     ```
2. **BUG-02 (`requirements.txt`):**
   - Đối soát toàn bộ `import` trong `De13_BTL/main.py`: ngoài thư viện chuẩn Python (`sys`, `os`, `csv`, `importlib`, `time`, `concurrent.futures`, `datetime`, `pathlib`, `ctypes`, `subprocess`), các thư viện ngoài là `numpy`, `cv2`, `PySide6`, `matplotlib`, `PIL`, và import động tùy chọn `pillow_heif`.
   - Thêm `pillow>=10.0` và dòng chú thích `# pillow-heif>=0.16` vào `De13_BTL/requirements.txt`.
3. **BUG-03 (`read_image_universal`):**
   - Ở nhánh OpenCV khi `grayscale=False`: nhận diện nhanh JPEG qua 2 magic bytes `0xFF 0xD8` để đi thẳng `cv2.IMREAD_COLOR` (không tốn thêm chi phí giải mã, giữ nguyên tốc độ và tự động xoay EXIF của JPEG).
   - Với định dạng khác (PNG/WEBP/TIFF...): kiểm tra `cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)`; nếu ảnh có 4 kênh (`BGRA`), thực hiện alpha-composite lên nền trắng:
     $$\text{out} = \text{clip}\!\left(\text{round}\!\left(\text{BGR} \cdot \alpha + 255 \cdot (1 - \alpha)\right),\, 0,\, 255\right)$$
   - Với ảnh không có kênh Alpha (RGB PNG, Grayscale PNG), vẫn trả qua `cv2.IMREAD_COLOR` để giữ nguyên hoàn toàn hành vi cũ.
   - Đồng bộ công thức alpha-composite nền trắng tương tự ở nhánh 3 (`QImage`).

---

## 5. Test case trước và sau khi sửa

### 5.1. Lệnh chạy kiểm thử
```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
```

### 5.2. Đối chiếu các Test Case chịu tác động trực tiếp

| Mã Test | Mô tả | Kết quả TRƯỚC sửa | Kết quả SAU sửa | Ghi chú minh bạch |
| :--- | :--- | :--- | :--- | :--- |
| `TC-12` (`test_tc12_contrast_stretch_custom_bounds_clipping`) | `contrast_stretch([20, 50, 100, 150, 220], r_min=50, r_max=150, s_min=10, s_max=210)` kỳ vọng `[10, 10, 110, 210, 210]` | **FAIL** (`AssertionError: 0 != 10`, ra `[0, 10, 110, 210, 255]`) | **PASS** (`[10, 10, 110, 210, 210]`) | Sửa trực tiếp bởi **BUG-01** |
| `TC-11`, `TC-13`, `TC-23` | Auto contrast stretch, ảnh đồng nhất màu, mảng rỗng `0×0` | **PASS** | **PASS** | Không làm hỏng hành vi hiện có |
| `TC-31` *(trước: probe lỗi BUG-03)* | PNG RGBA trong suốt (`A=0`) với ô đỏ (`A=255`) | *(Lần chạy sau khi vá code, trước khi cập nhật kỳ vọng test)* **FAIL** vì `test_tc31` cũ khẳng định hành vi lỗi `[0, 0, 0]` | **PASS** sau khi cập nhật kỳ vọng về đặc tả đúng `[255, 255, 255]` (nền trắng) & `[0, 0, 255]` (đỏ BGR) | Cập nhật đặc tả của probe test cũ khớp yêu cầu BUG-03 |
| `TC-33` *(mới)* | Kiểm tra bắt buộc `[20, 50, 100, 150, 220] -> [10, 10, 110, 210, 210]`, `r_max == r_min`, `s_max < s_min`, `NaN` | *(Chưa có)* | **PASS** | Test hồi quy mới cho **BUG-01** |
| `TC-34` *(mới)* | PNG RGBA gồm 3 mức alpha (`0`, `128`, `255`): so sánh nhánh OpenCV vs nhánh Pillow | *(Chưa có)* | **PASS** (`max_diff <= 1`) | Test hồi quy mới cho **BUG-03** |
| `TC-35` *(mới)* | Ảnh JPEG (`thiennhien.jpg`) và RGB PNG (`sample_test.png`) khớp tuyệt đối `cv2.IMREAD_COLOR` | *(Chưa có)* | **PASS** | Xác nhận không ảnh hưởng ảnh thường |
| `TC-36` *(mới)* | Kiểm tra `requirements.txt` có `pillow>=` và chú thích `pillow-heif` | *(Chưa có)* | **PASS** | Test hồi quy mới cho **BUG-02** |

### 5.3. Kiểm tra riêng 6 kịch bản bắt buộc (thực thi thực tế)

| STT | Kịch bản kiểm tra riêng | Kết quả thực tế ghi nhận | Trạng thái |
| :--- | :--- | :--- | :--- |
| 1 | Contrast Stretching tùy chỉnh (`[20, 50, 100, 150, 220]`, `r=[50,150]`, `s=[10,210]`) | `[[10, 10, 110, 210, 210]]` | **PASS** |
| 2 | Contrast Stretching tự động (`[60, 110, 160]`) | `[[0, 128, 255]]` | **PASS** |
| 3 | Ảnh đồng nhất màu (`5×5` toàn `128`) | Toàn bộ giữ nguyên `128` (`True`) | **PASS** |
| 4 | Ảnh PNG trong suốt (`px(0,0): RGBA=(255,0,0,0)`, `px(0,1): RGBA=(255,0,0,255)`) | `px(0,0) = [255, 255, 255]`, `px(0,1) = [0, 0, 255]` | **PASS** |
| 5 | Ảnh JPEG thông thường (`De13_BTL/assets/thiennhien.jpg`) | `shape=(1080, 1728, 3)`, `dtype=uint8`, khớp 100% `IMREAD_COLOR` | **PASS** |
| 6 | Đọc ảnh có đường dẫn tiếng Việt (`.../thư_mục_việt/ảnh_đẹp.png`) | Đọc thành công, `shape=(6, 8, 3)` (`True`) | **PASS** |

---

## 6. Tổng số PASS / FAIL

- **Lần chạy chuẩn trước sửa lỗi (`PROJECT_AUDIT.md`):** `30` tests — `29 PASS`, `1 FAIL` (`TC-12`).
- **Lần chạy trung gian ngay sau khi vá `main.py` (trước khi cập nhật kỳ vọng `TC-31`):** `32` tests — `31 PASS`, `1 FAIL` (`TC-12` chuyển sang PASS; `TC-31` probe lỗi cũ FAIL vì nền trong suốt đã chuyển từ `[0,0,0]` sang `[255,255,255]`).
- **Lần chạy cuối cùng sau khi cập nhật `TC-31` và bổ sung `TC-33`–`TC-36`:**
  - **Tổng số test cases đã chạy:** `36`
  - **PASS:** `36 / 36`
  - **FAIL:** `0`
  - **Thời gian thực thi:** `11.745s`

---

## 7. Lỗi còn tồn tại (Ngoài phạm vi đợt sửa ưu tiên này)

Theo phạm vi yêu cầu, các lỗi từ `BUG-04` đến `BUG-11` đã ghi nhận trong `De13_BTL/PROJECT_AUDIT.md` **chưa được sửa** và vẫn tồn tại trong mã nguồn hiện tại:

- **BUG-04 (Medium):** `otsu_threshold_full()` với ảnh đồng nhất màu (ví dụ toàn `128`) trả về ngưỡng `T = 0` và mặt nạ 100% trắng (`255`); mảng rỗng `0×0` gây chia cho `0`.
- **BUG-05 (Low):** `compute_pair_quality_metrics()` trả `cii = 0.0` cho ảnh đồng nhất (`std == 0`), chưa đồng nhất với giá trị `1.0` trong `_update_proc_cache(is_same_as_orig=True)`.
- **BUG-06 (Low):** `compute_mask_metrics()` chưa chặn mảng rỗng `0×0`; `calculate_histogram()` không cảnh báo nếu truyền trực tiếp ảnh 3 kênh.
- **BUG-07 (Medium):** `run_batch_benchmark()` và `_compare_all_methods_on_folder()` chạy vòng lặp chờ `ThreadPoolExecutor` trên Main UI Thread (có thể gây đứng giao diện tạm thời khi thư mục có nhiều ảnh lớn, chưa có nút hủy và chưa thống kê số ảnh lỗi bị bỏ qua).
- **BUG-08 (Low):** `save_results()` ghi đè tệp trùng tên không hỏi xác nhận và chưa đếm riêng số tệp ghi thành công khi `cv2.imencode` trả `False`.
- **BUG-09 (Low):** Mục 3 trong báo cáo `.txt` (`export_report()`) vẫn in nhận xét tĩnh.
- **BUG-10 (Low):** `read_image_universal()` và `log()` nuốt ngoại lệ im lặng; `open_log_directory()` chưa hỗ trợ lệnh `open` trên macOS.
- **BUG-11 (Low):** Mã thừa (`DATASET_100_DIR`, `generate_diverse_100_dataset`, QSS `#btnOpen`, import thừa).

> **Đánh giá trung thực:** 3 lỗi ưu tiên cao/trung bình thuộc phạm vi đợt này (`BUG-01`, `BUG-02`, `BUG-03`) đã được khắc phục và kiểm chứng thành công, nhưng dự án **chưa thể tuyên bố hoàn thiện tuyệt đối** vì vẫn còn các lỗi mức trung bình (`BUG-04`, `BUG-07`) và mức thấp (`BUG-05`, `BUG-06`, `BUG-08`–`BUG-11`) cần xử lý ở các đợt tiếp theo.

---

## 8. Những nội dung chưa thể kiểm chứng

1. **Cài đặt sạch trên môi trường mới từ `requirements.txt`:** mới xác minh khai báo `pillow>=10.0` và chạy trên `.venv` hiện có (`pillow 13.0.0`); chưa tạo môi trường ảo trống hoàn toàn để chạy `pip install -r De13_BTL/requirements.txt` qua mạng.
2. **Định dạng ảnh HEIC/HEIF/AVIF thực tế:** môi trường `.venv` hiện chưa cài `pillow-heif`, nên chưa kiểm chứng đọc ảnh `.heic`/`.heif` thực tế.
3. **Ảnh PNG 16-bit có kênh Alpha và ảnh PNG palette (`mode="P"`) có transparency phức tạp trên nhánh 3 (`QImage`):** mới kiểm chứng thực tế PNG 8-bit RGBA trên nhánh 1 (OpenCV) và nhánh 2 (Pillow); chưa ép chạy thực tế nhánh 3 (`QImage`) với tệp PNG Alpha.
4. **Kiểm thử giao diện trực quan (Manual UI / UAT):** toàn bộ kiểm thử GUI chạy ở chế độ `QT_QPA_PLATFORM=offscreen`, chưa kiểm chứng thao tác kéo thả từ Windows Explorer, hiển thị High-DPI scaling trên màn hình thật, và tương tác cửa sổ `BatchAnalyticsDialog` bằng chuột.
5. **Hệ điều hành khác (Linux / macOS):** toàn bộ kiểm thử chỉ thực hiện trên Windows.

