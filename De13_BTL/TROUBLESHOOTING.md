# Tài liệu Xử lý Sự cố (Troubleshooting Runbook)

Tài liệu này được thiết kế theo chuẩn vận hành **Application Support (L1 / L2 / L3)** cho ứng dụng desktop **"Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram" (`De13_BTL/main.py`)**.

---

## 1. Quy trình tiếp nhận & thu thập chẩn đoán nhanh (Triage Checklist)

Trước khi xử lý sự cố, kỹ sư hỗ trợ (L1/L2) cần thu thập tối thiểu các thông tin sau:

1. **Tệp nhật ký ứng dụng trong ngày:** `De13_BTL/logs/history_YYYY-MM-DD.log` (có thể mở trực tiếp từ tab **Nhật ký xử lý (Lịch sử)** → nút **Mở thư mục Log**).
2. **Thông tin môi trường chạy:**
   ```powershell
   .\.venv\Scripts\python.exe --version
   .\.venv\Scripts\python.exe -m pip list
   ```
3. **Thông tin dữ liệu đầu vào:** định dạng tệp ảnh (`.png`, `.jpg`, `.heic`, `.webp`...), kích thước pixel ($W \times H$), dung lượng tệp, đường dẫn có chứa ký tự tiếng Việt / thư mục OneDrive hay không.
4. **Thông báo lỗi chính xác:** ảnh chụp màn hình hộp thoại `QMessageBox`, nội dung trên thanh trạng thái (Status Bar) hoặc traceback trên terminal.

---

## 2. Danh mục Sự cố thường gặp & Hướng xử lý

### Sự cố 1: Ứng dụng không khởi động được — lỗi `ModuleNotFoundError` hoặc không nạp được Qt Platform Plugin

- **Mô tả lỗi:**
  Khi chạy `python De13_BTL\main.py`, chương trình thoát ngay với lỗi `ModuleNotFoundError: No module named 'PySide6'` / `'cv2'` / `'matplotlib'` / `'numpy'`, hoặc lỗi Qt `qt.qpa.plugin: Could not load the Qt platform plugin "windows"`.
- **Nguyên nhân có thể:**
  1. Người dùng chạy Python toàn cục (global Python) thay vì môi trường ảo `.venv` của dự án.
  2. Thư viện chưa được cài đặt đầy đủ từ `De13_BTL/requirements.txt` hoặc bị cài thiếu gói `pillow`.
  3. Xung đột biến môi trường `QT_PLUGIN_PATH` / `QT_QPA_PLATFORM` trên máy người dùng hoặc thiếu Visual C++ Redistributable (Windows).
- **Cách kiểm tra:**
  ```powershell
  # Kiểm tra đường dẫn Python đang dùng
  where.exe python
  # Kiểm tra danh sách gói trong .venv
  .\.venv\Scripts\python.exe -c "import numpy, cv2, PySide6, matplotlib; print('OK')"
  # Kiểm tra biến môi trường Qt
  Get-ChildItem Env:QT*
  ```
- **Hướng xử lý:**
  1. Kích hoạt đúng môi trường ảo:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
  2. Nếu chưa có `.venv` hoặc thiếu thư viện, cài đặt lại:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r De13_BTL\requirements.txt
     pip install pillow
     ```
  3. Nếu gặp lỗi Qt platform plugin trên Windows, xóa biến xung đột trong phiên PowerShell hiện tại rồi chạy lại:
     ```powershell
     Remove-Item Env:QT_PLUGIN_PATH -ErrorAction SilentlyContinue
     Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
     .\.venv\Scripts\python.exe De13_BTL\main.py
     ```
- **Kết quả sau xử lý:**
  Cửa sổ chính *"Tính histogram và nâng cao chất lượng ảnh - Đề tài 13"* mở lên bình thường, thanh trạng thái hiển thị *"Sẵn sàng — Nhấn 'Chọn ảnh/ tệp' hoặc kéo thả tệp ảnh vào khung bên trái."* và tệp `De13_BTL/logs/history_YYYY-MM-DD.log` ghi nhận dòng *"Khởi động hệ thống xử lý ảnh Đề tài 13."*
- **Điều kiện chuyển cấp hỗ trợ (Escalation):**
  - **Chuyển L2/IT Infrastructure** nếu máy người dùng bị chặn quyền chạy PowerShell script (`ExecutionPolicy`), bị chặn mạng/proxy nội bộ khi cài `pip`, hoặc thiếu Microsoft Visual C++ Redistributable cần quyền Administrator.
  - **Chuyển L3 (Developer)** nếu xung đột phiên bản giữa `PySide6` và `matplotlib` (backend `qtagg`) trên bản Python mới hơn chưa được hỗ trợ.

---

### Sự cố 2: Không mở được tệp ảnh — thông báo *"Không thể đọc tệp ảnh này (định dạng không hợp lệ hoặc tệp bị hỏng)"*

- **Mô tả lỗi:**
  Khi chọn ảnh hoặc kéo thả ảnh vào khung **Ảnh gốc**, hộp thoại cảnh báo hiện lên, khung ảnh vẫn trống và nút **Lưu ảnh...** / **Xuất báo cáo...** không được kích hoạt.
- **Nguyên nhân có thể:**
  1. Tệp ảnh có dung lượng 0 byte, bị tải về lỗi (truncated), hoặc thực chất là tệp văn bản/HTML bị đổi đuôi thành `.png`/`.jpg`.
  2. Tệp ảnh định dạng đặc thù (`.heic`, `.heif`, `.avif`, `.psd`, `.dds`) nhưng máy chưa cài `pillow` hoặc `pillow-heif` (`requirements.txt` mặc định chưa khai báo hai gói này).
  3. Tệp nằm trên thư mục đám mây OneDrive ở trạng thái *Online-only* chưa đồng bộ cục bộ hoặc đang bị tiến trình khác khóa độc quyền.
- **Cách kiểm tra:**
  ```powershell
  # Kiểm tra kích thước tệp và header (magic bytes)
  Get-Item "<duong_dan_anh>" | Select-Object Name, Length, Attributes
  # Kiểm tra khả năng giải mã qua hàm đọc đa tầng của ứng dụng
  .\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'De13_BTL'); import main; img = main.read_image_universal(r'<duong_dan_anh>'); print(None if img is None else (img.shape, img.dtype))"
  # Kiểm tra Pillow và pillow-heif
  .\.venv\Scripts\python.exe -c "import PIL; print('PIL:', PIL.__version__)"
  ```
- **Hướng xử lý:**
  1. Thử mở cùng tệp ảnh bằng Windows Photos/Paint để xác nhận tệp không bị hỏng.
  2. Nếu là ảnh `.gif`, `.ico`, `.tga`, `.webp`, `.psd`: đảm bảo đã cài `pip install pillow`. Nếu là ảnh iPhone `.heic`/`.heif`: cài thêm `pip install pillow-heif`.
  3. Nếu tệp nằm trên OneDrive, nhấn chuột phải chọn **Always keep on this device** hoặc sao chép tệp ra thư mục cục bộ (ví dụ `C:\Temp\`) rồi mở lại.
  4. Thử mở ảnh mẫu chuẩn `De13_BTL\assets\sample_test.png` để tách biệt lỗi do tệp người dùng với lỗi phần mềm.
- **Kết quả sau xử lý:**
  Ảnh hiển thị sắc nét trong khung **Ảnh gốc**, nhãn góc trên phải hiển thị đúng kích thước `W × H px • RGB (3 kênh)` hoặc `Ảnh xám (1 kênh)`, biểu đồ **Histogram ảnh gốc** tự động cập nhật.
- **Điều kiện chuyển cấp hỗ trợ (Escalation):**
  - **Chuyển L2** nếu nhiều tệp hợp lệ (mở được bằng phần mềm khác) cùng định dạng không đọc được trên một nhóm máy.
  - **Chuyển L3 (Developer)** nếu cần bổ sung logging chi tiết nguyên nhân thất bại trong `read_image_universal()` (hiện cả 3 tầng fallback đều nuốt exception và chỉ trả về `None`) hoặc cần xử lý chuẩn kênh Alpha (RGBA) ở tầng OpenCV.

---

### Sự cố 3: Ảnh sau nâng cao bị quá gắt, khuếch đại nhiễu hoặc báo kết luận *"XẤU ĐI"*

- **Mô tả lỗi:**
  Sau khi nhấn **Nâng cao ảnh** bằng **Cân bằng histogram (HE)** hoặc **Kéo giãn tương phản**, ảnh đầu ra xuất hiện hạt nhiễu mạnh ở vùng nền phẳng, cháy sáng/bệt tối, hoặc Bảng 1 hiển thị `KẾT LUẬN: XẤU ĐI (ΔQ < -5.0)`.
- **Nguyên nhân có thể:**
  1. Ảnh gốc đã có độ tương phản cao sẵn ($\sigma \ge 60$) hoặc độ sáng đã cân bằng tốt, áp dụng HE toàn cục gây kéo giãn quá mức.
  2. Ảnh nền phẳng có nhiễu hạt (ví dụ nhóm `nhieu_nen_phang`): CDF có độ dốc lớn tại vùng nền nên HE khuếch đại biên độ nhiễu.
  3. Người dùng chỉnh tay khoảng tham số `[r_min, r_max]` quá hẹp hoặc `[s_min, s_max]` không phù hợp khi dùng **Kéo giãn tương phản**.
- **Cách kiểm tra:**
  1. Xem **Bảng 1: Chỉ số trọng tâm tạo sự khác biệt** ở tab **Bảng so sánh chi tiết**: kiểm tra các dòng *Tỷ lệ bão hòa sáng/tối (Clip)*, *SSIM*, *AMBE* và cột *Đánh giá khác biệt*.
  2. Xem **Biểu đồ Histogram** trước và sau: nếu 2 đầu 0 và 255 tăng đột biến nghĩa là đang bị clipping.
- **Hướng xử lý:**
  1. Nhấn **Đặt lại** để khôi phục ảnh gốc.
  2. Chuyển sang phương pháp **CLAHE (Cân bằng cục bộ)** với thông số mặc định `Clip Limit = 2.0`, `Lưới ô = 8×8` (hoặc giảm `Clip Limit` xuống `1.2 – 1.8` nếu ảnh nhiều nhiễu).
  3. Nếu ảnh chỉ bị thiếu sáng hoặc lóa sáng nhẹ, chuyển sang **Biến đổi Gamma (γ)** (chọn preset `Tăng sáng (0.6)` hoặc `Giảm chói (1.6)`).
  4. Nếu dùng **Kéo giãn tương phản**, nhấn nút **Lấy Min-Max ảnh** để đặt lại khoảng đầu vào đúng theo thực tế ảnh.
- **Kết quả sau xử lý:**
  Ảnh đầu ra tự nhiên hơn, tỷ lệ bão hòa (Clip) được kiểm soát, SSIM tăng lên vùng bảo toàn cấu trúc ($\ge 0.75$) và nhãn đánh giá chuyển sang **TỐT HƠN** hoặc **TƯƠNG ĐƯƠNG**.
- **Điều kiện chuyển cấp hỗ trợ (Escalation):**
  - Đây là đặc tính toán học bình thường của xử lý ảnh (không phải lỗi phần mềm) — **xử lý xong tại L1** bằng hướng dẫn chọn thuật toán phù hợp.
  - **Chuyển L3 (Developer)** chỉ khi khách hàng/nghiệp vụ yêu cầu hiệu chỉnh trọng số bộ tiêu chí đánh giá `evaluate_enhancement_outcome()`.

---

### Sự cố 4: Kết quả Phân đoạn Otsu bất thường (toàn trắng 100% hoặc toàn đen 0%)

- **Mô tả lỗi:**
  Khi nhấn **Phân đoạn Otsu**, mặt nạ nhị phân hiển thị hoàn toàn màu trắng (100% đối tượng) hoặc hoàn toàn màu đen (0% đối tượng), ngưỡng $T = 0$ và đường cong phương sai $\sigma_B^2(t)$ nằm bệt ở 0.
- **Nguyên nhân có thể:**
  1. Ảnh đầu vào là ảnh đồng nhất hoàn toàn (chỉ có 1 mức xám duy nhất, ví dụ ảnh đen toàn phần, ảnh xám phẳng hoặc ảnh 1×1 pixel). Trong `otsu_threshold_full()`, khi chỉ có 1 mức xám, mẫu số $\omega_0(1-\omega_0) = 0$ ở mọi mức nên `variance` toàn 0 và `np.argmax(variance)` trả về `T = 0`. Với ảnh đồng nhất có giá trị $> 0$ (ví dụ 128), biểu thức `(gray_image > 0) * 255` đánh dấu toàn bộ 100% pixel là đối tượng.
  2. Ảnh bị mờ/tối cực đoan trước khi nâng cao làm phân bố 1 đỉnh đơn (unimodal).
- **Cách kiểm tra:**
  1. Quan sát thanh footer dưới khung ảnh: kiểm tra `Mức xám: [min..max]` và `Độ lệch chuẩn σ`. Nếu `min == max` và `σ == 0.0`, ảnh hoàn toàn phẳng không có đối tượng để tách.
  2. Quan sát đồ thị **Đường cong phương sai $\sigma^2(t)$** ở khung thứ 4 trong tab **Phân đoạn Otsu & So sánh**.
- **Hướng xử lý:**
  1. Xác nhận ảnh đầu vào có chứa đối tượng và nền phân biệt được (không phải ảnh trống/đơn sắc).
  2. Nếu ảnh có tương phản thấp nhưng `max > min`, chạy **CLAHE** hoặc **Kéo giãn tương phản** trước rồi mới bấm **Phân đoạn Otsu** để đối chiếu sự thay đổi ngưỡng $T$ và IoU/Dice.
- **Kết quả sau xử lý:**
  Đường cong $\sigma_B^2(t)$ có đỉnh cực đại rõ ràng tại ngưỡng $T \in (0, 255)$, mặt nạ nhị phân và bản đồ sai khác phản ánh đúng vùng đối tượng/nền.
- **Điều kiện chuyển cấp hỗ trợ (Escalation):**
  - **Chuyển L3 (Developer)** nếu cần thay đổi hành vi biên của `otsu_threshold_full()` đối với ảnh đồng nhất (ví dụ trả về cảnh báo thay vì mặt nạ toàn trắng 100%).

---

### Sự cố 5: Không lưu được ảnh kết quả, xuất báo cáo `.txt` hoặc xuất bảng `.csv`

- **Mô tả lỗi:**
  Khi bấm **Lưu ảnh...**, **Xuất báo cáo...** hoặc **Xuất CSV...**, hệ thống hiển thị hộp thoại lỗi (`Lỗi khi lưu`, `Lỗi khi xuất báo cáo`, `Lỗi xuất CSV`) hoặc báo lưu thành công nhưng kiểm tra thư mục không thấy tệp/bị ghi đè tệp cũ.
- **Nguyên nhân có thể:**
  1. Thư mục đích chỉ cho phép đọc (Read-only), nằm trong phân vùng hệ thống (`C:\Program Files\`), hoặc người dùng không có quyền ghi NTFS.
  2. Tệp `.csv` hoặc `.txt` đích đang được mở sẵn bằng Microsoft Excel / Notepad++ gây lỗi `PermissionError` (file lock trên Windows).
  3. Ổ đĩa đích đã đầy dung lượng.
  4. Lưu ý thiết kế hiện tại: nút **Lưu ảnh...** luôn xuất từ 4 đến 9 tệp PNG với tên cố định (`01_anh_goc.png` ... `09_otsu_tach_doi_tuong_sau_nang_cao.png`) và **tự động ghi đè** tệp trùng tên trong cùng thư mục mà không có hộp thoại xác nhận.
- **Cách kiểm tra:**
  1. Kiểm tra thông báo chi tiết trong hộp thoại lỗi (ví dụ `[Errno 13] Permission denied`).
  2. Kiểm tra tệp `De13_BTL/logs/history_YYYY-MM-DD.log` xem dòng *"Đã lưu X tệp ảnh kết quả vào..."* có được ghi nhận hay không.
  3. Kiểm tra dung lượng trống ổ đĩa và quyền ghi của thư mục đích:
     ```powershell
     Get-PSDrive C | Select-Object Used, Free
     ```
- **Hướng xử lý:**
  1. Đóng Excel hoặc chương trình đang giữ khóa tệp `.csv` / `.txt` đích.
  2. Tạo một thư mục con mới cho từng lần xuất (ví dụ `Documents\KetQua_De13\Lan_01\`) để tránh lỗi quyền ghi và tránh ghi đè kết quả lần chạy trước.
  3. Thử lưu lại và xác nhận các tệp `.png` mở được bình thường.
- **Kết quả sau xử lý:**
  Xuất đầy đủ 4 tệp PNG (khi chưa chạy Otsu) hoặc 9 tệp PNG (khi đã chạy Otsu), tệp báo cáo `.txt` UTF-8 và tệp `.csv` UTF-8-BOM mở không lỗi phông tiếng Việt trong Excel.
- **Điều kiện chuyển cấp hỗ trợ (Escalation):**
  - **Chuyển L2/IT Support** nếu lỗi quyền ghi do Group Policy, Antivirus (Controlled Folder Access của Windows Defender) chặn Python ghi tệp vào `Documents`/`Desktop`.
  - **Chuyển L3 (Developer)** nếu cần thêm hộp thoại xác nhận ghi đè, đặt tên tệp kèm timestamp, hoặc kiểm tra kết quả trả về `ok` của `cv2.imencode` khi mã hóa thất bại.

---

### Sự cố 6: Chạy *"Chạy thống kê"* hàng loạt hoặc *"So sánh cả 4 phương pháp"* bị đơ tạm thời hoặc thiếu số lượng ảnh

- **Mô tả lỗi:**
  1. Khi chọn thư mục ảnh lớn và nhấn **Chạy thống kê** hoặc **So sánh cả 4 phương pháp**, cửa sổ có thể tạm thời đứng hình (*Not Responding*).
  2. Tổng số ảnh hiển thị trong **Bảng 3** nhỏ hơn số tệp thấy trong thư mục Windows Explorer.
- **Nguyên nhân có thể:**
  1. Trong `main.py`, `run_batch_benchmark()` và `_compare_all_methods_on_folder()` chạy `ThreadPoolExecutor` nhưng vòng lặp thu kết quả vẫn chạy trên luồng giao diện chính (Main GUI Thread). Đặc biệt ở `_compare_all_methods_on_folder()` (trong `BatchAnalyticsDialog`), quá trình chạy cả 4 phương pháp không gọi `processEvents()` trong từng bước, dễ gây đứng giao diện tạm thời khi thư mục có nhiều ảnh độ phân giải cao (4K/12MP).
  2. Các tệp không có đuôi nằm trong `SUPPORTED_IMAGE_EXTS` (ví dụ `.txt`, `.pdf`, `.mp4`, thư mục con) không được quét (ứng dụng chỉ quét trực tiếp cấp 1 của thư mục bằng `iterdir()`, không quét đệ quy thư mục con).
  3. Các tệp ảnh hỏng trong thư mục bị `read_image_universal()` trả về `None` và bị bỏ qua im lặng (không hiển thị bộ đếm số ảnh lỗi bị bỏ qua).
- **Cách kiểm tra:**
  1. Mở **Task Manager** kiểm tra CPU/RAM của tiến trình `python.exe`: nếu CPU đang hoạt động mạnh nghĩa là chương trình vẫn đang xử lý, không phải treo cứng.
  2. Kiểm tra danh sách tệp trong thư mục đích:
     ```powershell
     Get-ChildItem "<thu_muc_anh>" -File | Group-Object Extension | Select-Object Name, Count
     ```
  3. Kiểm tra dòng tổng kết trong `De13_BTL/logs/history_YYYY-MM-DD.log` để đối chiếu số ảnh đã thống kê (`Thực nghiệm hàng loạt N ảnh...`).
- **Hướng xử lý:**
  1. Chờ tiến trình hoàn tất (không ép đóng giữa chừng nếu CPU đang xử lý); với bộ 100 ảnh chuẩn `De13_BTL/assets/dataset_100` (480×320 px), thời gian xử lý trung bình khoảng **3 – 6 giây**.
  2. Nếu chạy tập dữ liệu ảnh độ phân giải rất lớn (hàng trăm ảnh > 4000 px), chia nhỏ thành từng lô 50–100 ảnh hoặc giảm kích thước ảnh trước khi chạy đối chiếu 4 phương pháp.
  3. Đảm bảo tất cả ảnh cần thống kê nằm trực tiếp trong cùng một thư mục (không lồng trong thư mục con) và loại bỏ các tệp ảnh lỗi 0 byte.
- **Kết quả sau xử lý:**
  Thanh tiến trình chạy đến 100%, 4 thẻ KPI và Bảng 3 hiển thị đủ số ảnh hợp lệ, nút **Biểu đồ thống kê...** và **Xuất CSV...** được kích hoạt.
- **Điều kiện chuyển cấp hỗ trợ (Escalation):**
  - **Chuyển L3 (Developer)** nếu cần chuyển toàn bộ tác vụ Batch Benchmark và So sánh 4 phương pháp sang `QThread` / `QRunnable` thực sự có nút **Hủy (Cancel)**, hỗ trợ quét thư mục con, và báo cáo danh sách tệp ảnh lỗi bị bỏ qua.

---

### Sự cố 7: Lỗi hiển thị phông chữ tiếng Việt trong tệp log hoặc nút *"Mở thư mục Log"* không hoạt động trên macOS

- **Mô tả lỗi:**
  1. Khi xem tệp `De13_BTL/logs/history_YYYY-MM-DD.log` bằng lệnh `Get-Content` trên Windows PowerShell 5.1, chữ tiếng Việt bị lỗi mã hóa (mojibake).
  2. Khi mở tab Nhật ký không ghi thêm được dòng mới vào tệp log.
  3. Trên macOS, bấm **Mở thư mục Log** phát sinh lỗi không tìm thấy lệnh `xdg-open`.
- **Nguyên nhân có thể:**
  1. Ứng dụng ghi log bằng chuẩn `UTF-8` (không BOM), trong khi Windows PowerShell 5.1 mặc định đọc tệp bằng bảng mã hệ thống (Windows-1252/ANSI) nếu không chỉ định `-Encoding UTF8`.
  2. Thư mục `De13_BTL/logs/` bị chặn quyền ghi hoặc OneDrive đang khóa tệp; hàm `log()` nuốt ngoại lệ (`except Exception: pass`) nên không hiện cảnh báo.
  3. Hàm `open_log_directory()` chỉ tách 2 nhánh `win32` (`os.startfile`) và nhánh `else` dùng `xdg-open` (Linux), chưa có nhánh `open` cho macOS (`darwin`).
- **Cách kiểm tra:**
  ```powershell
  # Đọc tệp log đúng bảng mã UTF-8 trên PowerShell
  Get-Content De13_BTL\logs\history_2026-11-25.log -Encoding UTF8 -Tail 20
  ```
- **Hướng xử lý:**
  1. Mở tệp log trực tiếp trong tab **Nhật ký xử lý (Lịch sử)** của ứng dụng, bằng VS Code / Notepad (UTF-8), hoặc thêm `-Encoding UTF8` khi xem bằng PowerShell.
  2. Kiểm tra quyền ghi vào `De13_BTL/logs/` nếu tệp log mới không được tạo.
  3. Trên macOS, mở thư mục `De13_BTL/logs` thủ công bằng Finder.
- **Kết quả sau xử lý:**
  Nhật ký hiển thị đầy đủ tiếng Việt có dấu, rõ mốc thời gian `[YYYY-MM-DD HH:MM:SS]`.
- **Điều kiện chuyển cấp hỗ trợ (Escalation):**
  - **Chuyển L3 (Developer)** nếu cần hỗ trợ chính thức hệ điều hành macOS (`open` command) và bổ sung cảnh báo trên Status Bar khi ghi file log thất bại.

---

## 3. Ma trận Phân cấp Hỗ trợ (Escalation Matrix)

| Cấp hỗ trợ | Vai trò | Phạm vi xử lý | Điều kiện chuyển cấp tiếp theo |
| :--- | :--- | :--- | :--- |
| **L1 — Service Desk / App Support** | Hỗ trợ người dùng trực tiếp | Hướng dẫn sử dụng UI, kích hoạt `.venv`, kiểm tra tệp ảnh đầu vào, kiểm tra quyền ghi thư mục lưu, đọc log cơ bản, tư vấn chọn thuật toán (HE / Stretch / CLAHE / Gamma). | Lỗi tái hiện trên ảnh chuẩn `sample_test.png`, lỗi môi trường cần quyền Admin, hoặc lỗi phát sinh ngoại lệ không rõ nguyên nhân. |
| **L2 — Technical App Support** | Chẩn đoán kỹ thuật & môi trường | Phân tích traceback, kiểm tra xung đột gói Python/Qt/OpenCV/Pillow, xử lý khóa tệp OneDrive/Antivirus, chạy bộ kiểm thử tự động `De13_BTL/tests/test_app.py` để khoanh vùng lỗi. | Đã xác nhận lỗi bắt nguồn từ logic mã nguồn `main.py` (bug code), crash không được bắt ngoại lệ, hoặc yêu cầu thay đổi tính năng. |
| **L3 — Engineering / Developer** | Sửa lỗi mã nguồn & phát hành bản vá | Sửa lỗi trong `main.py`, cập nhật `requirements.txt`, tối ưu đa luồng `QThread`, xử lý edge cases, viết regression test và đóng gói phát hành. | — |

---

## 4. Lệnh Kiểm tra Sức khỏe Nhanh cho Support (Health Check)

Kỹ sư hỗ trợ có thể chạy bộ kiểm thử tự động đi kèm (chế độ headless `offscreen`, không cần thao tác chuột) để xác nhận toàn bộ thuật toán và luồng giao diện hoạt động bình thường trên máy người dùng:

```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
```

Nếu toàn bộ test cases báo `OK`, phần mềm và môi trường Python/PySide6/OpenCV/NumPy/Matplotlib/Pillow trên máy đang hoạt động ổn định; nguyên nhân sự cố nhiều khả năng nằm ở dữ liệu đầu vào cụ thể hoặc quyền truy cập tệp của người dùng.

