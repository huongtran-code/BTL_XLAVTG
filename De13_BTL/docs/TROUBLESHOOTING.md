# Tài liệu Xử lý Sự cố (Troubleshooting Runbook — L1 / L2 / L3)

Tài liệu vận hành chuẩn **Application Support** cho ứng dụng desktop **"Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram" (`De13_BTL/main.py`)**.

---

## 1. Quy trình Tiếp nhận & Thu thập Chẩn đoán Nhanh (Triage Checklist)

Trước khi chẩn đoán hoặc chuyển cấp sự cố, kỹ sư hỗ trợ (L1/L2) cần thu thập tối thiểu 4 thông tin sau:

1. **Tệp nhật ký ứng dụng trong ngày:** `De13_BTL/logs/history_YYYY-MM-DD.log` (mở nhanh qua tab **Nhật ký xử lý (Lịch sử)** → nút **Mở thư mục Log**).
2. **Thông tin môi trường Python & thư viện:**
   ```powershell
   .\.venv\Scripts\python.exe --version
   .\.venv\Scripts\python.exe -m pip list
   ```
3. **Thông tin dữ liệu đầu vào:** định dạng tệp ảnh (`.png`, `.jpg`, `.webp`, `.heic`...), kích thước pixel ($W \times H$), dung lượng tệp, đường dẫn có ký tự tiếng Việt / nằm trên thư mục đồng bộ OneDrive hay không.
4. **Thông báo lỗi chính xác:** ảnh chụp hộp thoại `QMessageBox`, thông điệp trên Status Bar hoặc traceback từ terminal.

---

## 2. Lệnh Kiểm tra Sức khỏe Nhanh (Application Health Check)

Kỹ sư hỗ trợ có thể chạy bộ **45 kiểm thử tự động** đi kèm (chế độ headless `offscreen`, không cần tương tác chuột) để khoanh vùng nhanh lỗi thuộc về **môi trường/phần mềm** hay **dữ liệu người dùng**:

```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
```

- Nếu kết quả báo **`Ran 45 tests ... OK`**: môi trường `Python / PySide6 / OpenCV / NumPy / Matplotlib / Pillow` và toàn bộ thuật toán cốt lõi đang hoạt động ổn định; tập trung kiểm tra tệp ảnh đầu vào hoặc quyền thư mục của người dùng.
- Nếu có test **FAIL**: gửi kèm log output đầy đủ khi chuyển cấp lên **L2/L3**.

---

## 3. Danh mục Sự cố Thường gặp & Hướng Xử lý

### Sự cố 1: Ứng dụng không khởi động — lỗi `ModuleNotFoundError` hoặc Qt Platform Plugin

- **Mô tả lỗi:** Khi chạy `python De13_BTL\main.py`, chương trình thoát ngay với lỗi `ModuleNotFoundError` (`PySide6`, `cv2`, `matplotlib`, `numpy`, `PIL`) hoặc `qt.qpa.plugin: Could not load the Qt platform plugin "windows"`.
- **Nguyên nhân có thể:**
  1. Chạy Python toàn cục thay vì môi trường ảo `.venv`.
  2. Chưa cài đủ thư viện từ `De13_BTL/requirements.txt`.
  3. Xung đột biến môi trường `QT_PLUGIN_PATH` / `QT_QPA_PLATFORM` hoặc thiếu Visual C++ Redistributable trên Windows.
- **Cách kiểm tra:**
  ```powershell
  where.exe python
  .\.venv\Scripts\python.exe -c "import numpy, cv2, PySide6, matplotlib, PIL; print('OK')"
  Get-ChildItem Env:QT*
  ```
- **Hướng xử lý:**
  1. Kích hoạt `.venv` và cài đặt đúng `De13_BTL/requirements.txt`:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r De13_BTL\requirements.txt
     ```
  2. Nếu lỗi Qt plugin, xóa biến xung đột trong phiên hiện tại rồi chạy lại:
     ```powershell
     Remove-Item Env:QT_PLUGIN_PATH -ErrorAction SilentlyContinue
     Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
     .\.venv\Scripts\python.exe De13_BTL\main.py
     ```
- **Kết quả sau xử lý:** Cửa sổ chính mở bình thường, Status Bar hiện *"Sẵn sàng..."*, tệp `De13_BTL/logs/history_YYYY-MM-DD.log` ghi nhận dòng khởi động.
- **Điều kiện chuyển cấp:** Chuyển **L2/IT Infra** nếu máy bị chặn `ExecutionPolicy`, chặn proxy `pip`, hoặc thiếu quyền Admin cài Visual C++ Redistributable; chuyển **L3 (Developer)** nếu xung đột phiên bản `PySide6` / `matplotlib`.

---

### Sự cố 2: Không mở được tệp ảnh — *"Không thể đọc tệp ảnh này (định dạng không hợp lệ hoặc tệp bị hỏng)"*

- **Mô tả lỗi:** Khi chọn hoặc kéo thả tệp ảnh, hộp thoại cảnh báo hiện lên, khung ảnh vẫn trống và nút **Lưu ảnh...** / **Xuất báo cáo...** vẫn bị khóa.
- **Nguyên nhân có thể:**
  1. Tệp có dung lượng 0 byte, bị tải lỗi (truncated), hoặc tệp văn bản/HTML đổi đuôi giả `.png`/`.jpg`.
  2. Ảnh định dạng Apple `.heic`/`.heif` nhưng máy chưa cài gói tùy chọn `pillow-heif`.
  3. Tệp nằm trên OneDrive ở trạng thái *Online-only* chưa đồng bộ cục bộ hoặc đang bị ứng dụng khác khóa.
- **Cách kiểm tra:**
  ```powershell
  Get-Item "<duong_dan_anh>" | Select-Object Name, Length, Attributes
  .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'De13_BTL'); import main; img = main.read_image_universal(r'<duong_dan_anh>'); print(None if img is None else (img.shape, img.dtype))"
  ```
- **Hướng xử lý:**
  1. Mở thử tệp bằng Windows Photos/Paint để xác nhận tệp không bị hỏng.
  2. Nếu là ảnh `.heic`/`.heif`: cài thêm `pip install pillow-heif`.
  3. Nếu tệp nằm trên OneDrive, chọn **Always keep on this device** hoặc sao chép ra thư mục cục bộ rồi mở lại.
  4. Kiểm chứng bằng ảnh mẫu chuẩn `De13_BTL\assets\sample_test.png` để tách biệt lỗi tệp với lỗi phần mềm.
  - *Lưu ý về ảnh PNG trong suốt (RGBA):* Phiên bản hiện tại đã ghép nền trắng `(255, 255, 255)` đồng nhất trên cả nhánh OpenCV, Pillow và Qt QImage (`BUG-03` đã sửa).
- **Kết quả sau xử lý:** Ảnh hiển thị đúng kích thước `W × H px`, biểu đồ Histogram cập nhật tức thì.
- **Điều kiện chuyển cấp:** Chuyển **L2** nếu nhiều ảnh hợp lệ cùng định dạng không đọc được trên một nhóm máy; chuyển **L3 (Developer)** nếu cần bổ sung ghi log chi tiết mã lỗi giải mã trong `read_image_universal()` (`BUG-10`).

---

### Sự cố 3: Ảnh sau nâng cao bị quá gắt, khuếch đại nhiễu hoặc đánh giá *"XẤU ĐI"*

- **Mô tả lỗi:** Sau khi chạy **Cân bằng histogram (HE)** hoặc **Kéo giãn tương phản**, ảnh xuất hiện nhiễu hạt ở vùng nền phẳng, cháy sáng/bệt tối, hoặc Bảng 1 báo `KẾT LUẬN: XẤU ĐI (ΔQ < -5.0)`.
- **Nguyên nhân có thể:**
  1. Ảnh gốc vốn có tương phản cao ($\sigma \ge 60$) hoặc có vùng nền phẳng nhiều nhiễu hạt — HE toàn cục khuếch đại độ dốc CDF tại vùng nền.
  2. Khoảng tham số tùy chỉnh `[r_min, r_max]` / `[s_min, s_max]` đặt quá hẹp. *(Lưu ý: lỗi kẹp biên `s_min`/`s_max` trong `contrast_stretch()` đã được sửa ở `BUG-01` — mọi pixel ngoài `[r_min, r_max]` giờ kẹp đúng tại `[s_min, s_max]`.)*
- **Cách kiểm tra:** Xem **Bảng 1** ở tab **Bảng so sánh chi tiết** (kiểm tra *Tỷ lệ bão hòa Clip %*, *SSIM*, *AMBE*) và quan sát 2 đầu `0` / `255` trên **Biểu đồ Histogram**.
- **Hướng xử lý:**
  1. Nhấn **Đặt lại** để khôi phục ảnh gốc.
  2. Chuyển sang **CLAHE (Cân bằng cục bộ)** với `Clip Limit = 1.5 – 2.0`, `Lưới ô = 8×8` để kiểm soát nhiễu nền.
  3. Nếu chỉ cần chỉnh độ sáng, chuyển sang **Biến đổi Gamma (γ)** (`0.6` tăng sáng / `1.6` giảm chói).
  4. Nếu dùng **Kéo giãn tương phản**, nhấn **Lấy Min-Max ảnh** để đặt lại khoảng đầu vào theo thực tế ảnh.
- **Kết quả sau xử lý:** Giảm tỷ lệ bão hòa (Clip), tăng SSIM ($\ge 0.75$) và hình ảnh đầu ra tự nhiên hơn.
- **Điều kiện chuyển cấp:** Xử lý dứt điểm tại **L1** (đặc tính toán học chuẩn của thuật toán); chỉ chuyển **L3** nếu nghiệp vụ yêu cầu đổi trọng số bộ chấm điểm `evaluate_enhancement_outcome()`.

---

### Sự cố 4: Phân đoạn Otsu trả về mặt nạ đen hoàn toàn (`0%` đối tượng)

- **Mô tả lỗi:** Sau khi nhấn **Phân đoạn Otsu**, mặt nạ hiển thị toàn đen (`0.00%` đối tượng), đường cong phương sai $\sigma_B^2(t)$ nằm bệt tại `0.0`.
- **Nguyên nhân có thể:**
  1. Ảnh đầu vào là **ảnh đồng nhất hoàn toàn** (`min == max = c`, ví dụ toàn đen `0`, toàn xám `128`, hoặc toàn trắng `255`). Theo hành vi chuẩn hóa sau khi sửa `BUG-04`, ảnh đơn sắc chỉ có 1 lớp nên `otsu_threshold_full()` trả về ngưỡng `T = c`, `mask` toàn `0` (`0%` đối tượng) và `variance` toàn `0.0` (không chia cho `0`, không sinh `NaN`).
  2. Ảnh bị mất tương phản cực đoan khiến mọi pixel dồn về 1 mức xám duy nhất.
- **Cách kiểm tra:** Kiểm tra dòng thông số chân khung ảnh: nếu `Mức xám: [c..c]` và `Độ lệch chuẩn σ: 0.0`, ảnh hoàn toàn phẳng không có đối tượng để tách.
- **Hướng xử lý:**
  1. Xác nhận ảnh đầu vào có chứa đối tượng và nền phân biệt được.
  2. Nếu ảnh tối/mờ nhưng `max > min`, chạy **CLAHE** hoặc **Kéo giãn tương phản** trước rồi mới bấm **Phân đoạn Otsu**.
- **Kết quả sau xử lý:** Đường cong $\sigma_B^2(t)$ xuất hiện đỉnh cực đại rõ ràng tại ngưỡng $T \in (0, 255)$ và mặt nạ tách rõ đối tượng/nền.
- **Điều kiện chuyển cấp:** Xử lý tại **L1** nếu nguyên nhân là ảnh đầu vào đơn sắc; chuyển **L3** nếu ảnh đa sắc bình thường (`σ > 0`) nhưng vẫn trả mặt nạ toàn đen bất thường.

---

### Sự cố 5: Không lưu được ảnh kết quả, báo cáo `.txt` hoặc tệp `.csv`

- **Mô tả lỗi:** Khi bấm **Lưu ảnh...**, **Xuất báo cáo...** hoặc **Xuất CSV...**, ứng dụng hiện hộp thoại lỗi (`PermissionError` / không ghi được tệp) hoặc ghi đè mất kết quả cũ.
- **Nguyên nhân có thể:**
  1. Thư mục đích chỉ đọc (Read-only), nằm trong phân vùng hệ thống, hoặc bị Windows Defender Controlled Folder Access chặn.
  2. Tệp `.csv` / `.txt` đích đang mở sẵn trong Excel gây khóa tệp (file lock).
  3. Ổ đĩa đích hết dung lượng.
  4. Lưu ý thiết kế (`BUG-08` đã xử lý): **Lưu ảnh...** sẽ tự động hiện hộp thoại **Xác nhận ghi đè** nếu thư mục đích đã tồn tại tệp cùng tên (`01_anh_goc.png`...`09_...png`), đồng thời cảnh báo riêng nếu có tệp mã hóa PNG thất bại.
- **Cách kiểm tra:** Kiểm tra thông báo lỗi chi tiết trong `QMessageBox`, kiểm tra dung lượng ổ đĩa (`Get-PSDrive C`), và kiểm tra tệp log `De13_BTL/logs/history_YYYY-MM-DD.log`.
- **Hướng xử lý:**
  1. Đóng Excel / trình soạn thảo đang mở tệp đích.
  2. Tạo thư mục con riêng cho từng lần xuất (ví dụ `Documents\KetQua_De13\Lan_01\`) để tránh lỗi quyền và tránh ghi đè.
- **Kết quả sau xử lý:** Xuất đầy đủ 4–9 tệp `.png`, báo cáo `.txt` UTF-8 và bảng `.csv` UTF-8-BOM mở đúng tiếng Việt trên Excel.
- **Điều kiện chuyển cấp:** Chuyển **L2/IT Support** nếu bị chặn quyền ghi bởi Group Policy/Antivirus; chuyển **L3** nếu cần bổ sung hộp thoại xác nhận ghi đè hoặc tự động gắn timestamp vào tên tệp.

---

### Sự cố 6: Chạy *"Chạy thống kê"* hàng loạt chậm, cần hủy giữa chừng hoặc thiếu số ảnh

- **Mô tả lỗi:**
  1. Thư mục có nhiều ảnh độ phân giải cao nên thanh tiến độ chạy lâu, người dùng muốn dừng giữa chừng.
  2. Tổng số ảnh trong **Bảng 3** nhỏ hơn số tệp thấy trong Windows Explorer.
- **Nguyên nhân có thể:**
  1. Thư mục chứa tệp không phải ảnh, chứa thư mục con (ứng dụng chỉ quét trực tiếp cấp 1 bằng `iterdir()`), hoặc chứa tệp ảnh bị hỏng.
  2. Phiên bản hiện tại (`BUG-07` đã sửa) đã chạy Batch Benchmark và So sánh 4 phương pháp hoàn toàn trên **`QThread` nền** (không chặn giao diện), hiển thị nút **Hủy thống kê** / **Hủy so sánh**, và ghi rõ số tệp lỗi bị bỏ qua (`bỏ qua X tệp lỗi`) trên Status Bar & tệp log.
- **Cách kiểm tra:**
  1. Kiểm tra Status Bar và tệp `De13_BTL/logs/history_YYYY-MM-DD.log` để xem số ảnh đã xử lý và số tệp lỗi bị bỏ qua (`bỏ qua N tệp lỗi`).
  2. Kiểm tra phần mở rộng tệp trong thư mục:
     ```powershell
     Get-ChildItem "<thu_muc_anh>" -File | Group-Object Extension | Select-Object Name, Count
     ```
- **Hướng xử lý:**
  1. Nếu cần dừng ngay, nhấn nút đỏ **Hủy thống kê** (hoặc **Hủy so sánh** trong hộp thoại Biểu đồ); các ảnh đã xử lý xong vẫn được hiển thị an toàn.
  2. Đưa tất cả ảnh cần thống kê vào cùng 1 cấp thư mục và loại bỏ tệp 0 byte / tệp hỏng.
  3. Nếu gặp hộp thoại `Lỗi thống kê hàng loạt`, chụp lại thông báo lỗi và đính kèm tệp log ngày hôm đó.
- **Kết quả sau xử lý:** Giao diện phản hồi mượt trong suốt quá trình xử lý, thanh tiến độ cập nhật liên tục, kết quả thống kê/CSV/biểu đồ xuất bình thường.
- **Điều kiện chuyển cấp:** Chuyển **L2** nếu lỗi xuất hiện trên một thư mục ảnh cụ thể để cô lập tệp gây lỗi; chuyển **L3 (Developer)** nếu phát sinh hộp thoại `Lỗi thống kê hàng loạt` lặp lại hoặc tràn RAM trên tập hàng nghìn ảnh 4K+.

---

### Sự cố 7: Lỗi phông tiếng Việt khi đọc tệp log bằng PowerShell hoặc cảnh báo không ghi được log

- **Mô tả lỗi:** Xem `De13_BTL/logs/history_YYYY-MM-DD.log` bằng `Get-Content` trên PowerShell 5.1 bị lỗi dấu tiếng Việt, hoặc Status Bar hiện *"Cảnh báo: Không thể ghi tệp nhật ký (...)"*.
- **Nguyên nhân có thể:**
  1. Ứng dụng ghi log chuẩn `UTF-8` không BOM, còn Windows PowerShell 5.1 mặc định đọc theo bảng mã ANSI nếu không truyền `-Encoding UTF8`.
  2. Thư mục `De13_BTL/logs/` bị khóa quyền ghi bởi OneDrive/Antivirus (từ đợt sửa `BUG-10`, lỗi ghi log được cảnh báo trực tiếp trên Status Bar và nguyên nhân lỗi đọc ảnh được ghi chi tiết vào log; nút **Mở thư mục Log** đã hỗ trợ đủ Windows `os.startfile`, macOS `open`, Linux `xdg-open`).
- **Cách kiểm tra & xử lý:**
  ```powershell
  Get-Content De13_BTL\logs\history_YYYY-MM-DD.log -Encoding UTF8 -Tail 30
  ```
  Hoặc xem trực tiếp trong tab **Nhật ký xử lý (Lịch sử)** / mở bằng VS Code / Notepad. Trên macOS, mở thư mục `De13_BTL/logs/` thủ công bằng Finder.
- **Kết quả sau xử lý:** Đọc rõ tiếng Việt có dấu và mốc thời gian `[YYYY-MM-DD HH:MM:SS]`.
- **Điều kiện chuyển cấp:** Chuyển **L3** nếu triển khai chính thức trên macOS hoặc cần bổ sung cảnh báo khi ghi file log thất bại.

---

## 4. Ma trận Phân cấp Hỗ trợ (Escalation Matrix)

| Cấp hỗ trợ | Vai trò | Phạm vi xử lý | Điều kiện chuyển cấp tiếp theo |
| :--- | :--- | :--- | :--- |
| **L1 — Service Desk / App Support** | Hỗ trợ người dùng trực tiếp | Hướng dẫn thao tác theo `USER_GUIDE.md`, kích hoạt `.venv`, kiểm tra tệp ảnh đầu vào, kiểm tra quyền thư mục lưu, đọc log hằng ngày, tư vấn chọn thuật toán (HE / Stretch / CLAHE / Gamma). | Lỗi tái hiện trên ảnh chuẩn `sample_test.png`, cần quyền Admin hệ thống, hoặc phát sinh ngoại lệ không rõ nguyên nhân. |
| **L2 — Technical App Support** | Chẩn đoán kỹ thuật & môi trường | Chạy bộ Health Check `40` test cases (`test_app.py`), phân tích traceback, xử lý xung đột gói Python/Qt/OpenCV/Pillow, xử lý khóa tệp OneDrive/Antivirus, cô lập dữ liệu gây lỗi. | Đã xác nhận lỗi bắt nguồn từ mã nguồn `main.py` (defect mới hoặc backlog `BUG-05..11`) cần phát hành bản vá. |
| **L3 — Engineering / Developer** | Sửa lỗi mã nguồn & phát hành | Sửa lỗi trong `main.py`, cập nhật `requirements.txt`, viết regression test và đóng gói bản phát hành mới. | — |

