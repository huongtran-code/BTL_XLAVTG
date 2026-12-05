# Danh sách Test Cases & Kết quả Thực thi (Functional & Edge-Case Testing)

**Môi trường kiểm thử thực tế:**
- OS: Windows (PowerShell 5.1)
- Python: `3.12.9` (`.venv`)
- Packages: `numpy 2.5.4`, `opencv-python 5.0.0.93`, `PySide6 6.12.0`, `matplotlib 3.11.2`, `pillow 13.0.0`
- Command thực thi:
  ```powershell
  $env:QT_QPA_PLATFORM='offscreen'
  .\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
  ```
- File mã nguồn test tự động: [`De13_BTL/tests/test_app.py`](test_app.py)
- Tổng kết lần chạy gần nhất: **30 test cases đã thực thi — 29 PASS, 1 FAIL** (thời gian `12.532s`).

---

## 1. Nhóm mở ảnh & dữ liệu đầu vào không hợp lệ

| ID | Chức năng / Kịch bản | Dữ liệu đầu vào | Kết quả mong đợi | Kết quả thực tế | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TC-01 | Mở ảnh PNG & JPG hợp lệ | `assets/sample_test.png`, `assets/thiennhien.jpg` | Trả về mảng `uint8` 3 kênh BGR không rỗng | Đọc đúng `ndim=3`, `shape[2]=3`, `uint8` | **PASS** |
| TC-02 | Mở ảnh đường dẫn Unicode tiếng Việt | Thư mục & tên tệp có dấu tiếng Việt | Đọc thành công, pixel trùng khớp 100% | Khớp hoàn toàn với mảng gốc | **PASS** |
| TC-03 | Mở ảnh qua tầng fallback Pillow (`.gif`) | Tệp GIF mức xám 32×64 | Trả về `(32, 64, 3)` khi màu và `(32, 64)` khi xám | Khớp kích thước ở cả 2 chế độ | **PASS** |
| TC-04 | Tệp không tồn tại | Đường dẫn giả không có trên đĩa | Không crash, trả về `None` | Trả về `None` | **PASS** |
| TC-05 | Tệp rỗng 0 byte | `empty.png` (0 byte) | Không crash, trả về `None` | Trả về `None` | **PASS** |
| TC-06 | Tệp văn bản đổi đuôi `.png` | `corrupt.png` chứa chuỗi ASCII | Không crash, trả về `None` | Trả về `None` | **PASS** |
| TC-07 | Truyền đường dẫn là thư mục | Thư mục tạm `self.tmp` | Không crash, trả về `None` | Trả về `None` | **PASS** |
| TC-08 | Tệp JPEG bị cắt cụt (truncated) | 40 byte đầu của `thiennhien.jpg` | Không crash, trả về `None` | Trả về `None` | **PASS** |

---

## 2. Nhóm thuật toán cốt lõi & trường hợp biên

| ID | Chức năng / Kịch bản | Dữ liệu đầu vào | Kết quả mong đợi | Kết quả thực tế | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TC-09 | Tính Histogram 256 mức xám | Ma trận 2×3 gồm `[0, 0, 128, 128, 128, 255]` | Tổng = 6, `h[0]=2, h[128]=3, h[255]=1` | Chính xác từng bin, `int64`, shape `(256,)` | **PASS** |
| TC-10 | Đối chiếu Histogram với `cv2.calcHist` | Ảnh ngẫu nhiên 120×160 `uint8` | Khớp tuyệt đối 256 phần tử | `np.array_equal == True` | **PASS** |
| TC-11 | Contrast Stretching tự động Min-Max | Ảnh dải hẹp `[50..150]` | Mở rộng về `[0..255]`, `std` tăng | `min=0`, `max=255`, `std` tăng | **PASS** |
| TC-12 | Contrast Stretching khoảng tùy chỉnh `[r_min, r_max] → [s_min, s_max]` | `[20, 50, 100, 150, 220]`, `r=[50,150]`, `s=[10,210]` | Pixel ngoài `[r_min, r_max]` bị chặn tại `[s_min, s_max] = [10, 210]` | Trả về `[0, 10, 110, 210, 255]` — `lut` clip ở `[0, 255]` thay vì `[s_min, s_max]` | **FAIL** |
| TC-13 | Contrast Stretching ảnh đồng nhất | Ảnh 30×30 toàn giá trị `120` | Không chia cho 0, trả về bản sao giống ảnh gốc | Trả về bản sao bằng ảnh gốc | **PASS** |
| TC-14 | Histogram Equalization ảnh tương phản thấp | Ảnh ngẫu nhiên dải `[80..119]` | Mở rộng `[0..255]`, `std` tăng > 2× | `min=0`, `max=255`, `std` tăng mạnh | **PASS** |
| TC-15 | Histogram Equalization ảnh đồng nhất | Ảnh 25×25 toàn `0` | Không chia cho 0, trả về bản sao giống ảnh gốc | Trả về bản sao bằng ảnh gốc | **PASS** |
| TC-16 | CLAHE & Biến đổi Gamma | Ảnh tối 64×64 (`[10..69]`) | CLAHE tăng `std`; `γ=0.5` sáng hơn, `γ=2.0` tối hơn, `γ=1.0` giữ nguyên | Khớp toàn bộ kiểm chứng | **PASS** |
| TC-17 | CLAHE trường hợp biên ảnh siêu nhỏ | Ảnh 2×2 với `tile_grid=8` | Tự hạ lưới / fallback HE, không crash | Trả về ảnh `(2, 2)` `uint8` hợp lệ | **PASS** |
| TC-18 | Nâng cao ảnh màu trong không gian CIE LAB | `assets/sample_test.png` qua cả 4 phương pháp | Giữ kích thước, độ lệch trung bình kênh A/B < 8 | Cả 4 phương pháp đều bảo toàn sắc độ | **PASS** |
| TC-19 | Phân đoạn Otsu đối chiếu `cv2.THRESH_OTSU` | Ảnh 2 đỉnh rõ (mean 50 và 200) | Ngưỡng $T$ sai lệch $\le 1$ so với OpenCV, $T \in (80, 170)$ | Khớp ngưỡng và mặt nạ nhị phân | **PASS** |
| TC-20 | Otsu trường hợp biên ảnh đồng nhất | Ảnh 40×40 toàn `128` | Ghi nhận hành vi biên hiện tại | Trả `T=0`, `var=0`, mặt nạ 100% trắng (ghi nhận vào Audit) | **PASS** (đo hành vi biên) |
| TC-21 | Chỉ số so sánh mặt nạ & chất lượng cặp ảnh | 2 mặt nạ giao 30 / hợp 70; 2 ảnh giống hệt nhau | `IoU=42.857%`, `Dice=60%`, `Diff=40%`; `MSE=0, PSNR=inf, SSIM=1, CII=1` | Khớp độ chính xác 4 chữ số thập phân | **PASS** |
| TC-22 | Trường hợp biên ảnh `1×1` pixel | Ảnh BGR 1×1 `[100, 120, 140]` | Không crash qua 4 phương pháp & thống kê | Không crash; ghi nhận `CII=0.0` khi `std=0` | **PASS** |
| TC-23 | Trường hợp biên mảng rỗng `(0, 0)` | `np.empty((0, 0), dtype=uint8)` | Phát hiện lỗi không có guard đầu vào | Phát sinh `ValueError` tại `gray_image.min()` (ghi nhận vào Audit) | **PASS** (xác nhận lỗi) |

---

## 3. Nhóm kiểm thử tích hợp giao diện (PySide6 Headless GUI)

| ID | Chức năng / Kịch bản | Thao tác mô phỏng | Kết quả mong đợi | Kết quả thực tế | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TC-24 | Hiển thị ảnh màu & chuyển chế độ ảnh xám | `load_image(sample_test.png)` → bật/tắt `chk_gray_orig` | Canvas dùng `Format_RGB888`, bật xám chuyển `Format_Grayscale8`, tắt quay về `RGB888` | Khớp định dạng `QImage`, nút Lưu & Báo cáo được bật | **PASS** |
| TC-25 | Mở ảnh hỏng trên giao diện | `load_image(broken.png)` | Hiện hộp thoại cảnh báo `QMessageBox.warning`, không đổi trạng thái, nút Lưu vẫn khóa | `warning` gọi đúng 1 lần, `original is None` | **PASS** |
| TC-26 | Áp dụng cả 4 phương pháp & bảng so sánh + Đặt lại | Lần lượt chọn 4 phương pháp → `apply_enhancement()` → `reset()` | Cập nhật ảnh sau, histogram, Bảng 1 & Bảng 2; `reset()` khôi phục ảnh gốc | Tất cả 4 phương pháp & `reset()` hoạt động chính xác | **PASS** |
| TC-27 | Phân đoạn Otsu, 3 chế độ xem & nạp Ground Truth | `apply_otsu()` → chuyển 3 `VIEW_MODES` → nạp GT 50×50 | Tự chuyển tab Otsu, hiện IoU/Dice, 3 chế độ xem hợp lệ, GT tự resize & hiện dòng IoU vs GT | Khớp đầy đủ | **PASS** |
| TC-28 | Lưu ảnh kết quả & Xuất báo cáo `.txt` | `save_results()` + `export_report()` sau khi chạy Stretch & Otsu | Xuất đủ 9 tệp PNG đọc lại được + tệp `.txt` UTF-8 có tiêu đề và chỉ số IoU | 9/9 tệp PNG hợp lệ, tệp báo cáo đúng nội dung | **PASS** |
| TC-29 | Chạy thống kê nhiều ảnh có lẫn tệp hỏng + Xuất CSV | Thư mục gồm 2 ảnh hợp lệ + 1 ảnh hỏng → `run_batch_benchmark()` → `export_batch_csv()` | Không crash, xử lý 2 ảnh hợp lệ, xuất CSV 3 dòng (header + 2 ảnh) | Đúng 2 kết quả, CSV hợp lệ | **PASS** |
| TC-30 | Bấm nút xử lý khi chưa nạp ảnh | Gọi `apply_enhancement`, `apply_otsu`, `save_results`, `export_report` khi `original=None` | Không crash, hiển thị thông báo nhắc chọn ảnh 4 lần | `QMessageBox.information` gọi 4/4 lần | **PASS** |

---

## 4. Các hạng mục CHƯA kiểm thử tự động (Manual Verification Needed)

- Thao tác kéo thả tệp từ Windows Explorer bằng chuột thật (`dragEnterEvent` / `dropEvent`).
- Kiểm thử tương tác cửa sổ phóng to `ZoomDialog` và hộp thoại `BatchAnalyticsDialog` (bao gồm nút *So sánh cả 4 phương pháp* và *Lưu biểu đồ PNG*) trên màn hình độ phân giải HiDPI (125% / 150% scaling).
- Kiểm thử hiệu năng & bộ nhớ trên tập ảnh lớn độ phân giải cao (ví dụ 500+ ảnh 4K).
- Kiểm thử giải mã ảnh định dạng `.heic` / `.avif` (môi trường `.venv` hiện chưa cài `pillow-heif`).
