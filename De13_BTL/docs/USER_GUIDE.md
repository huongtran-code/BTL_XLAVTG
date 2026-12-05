# Hướng dẫn Sử dụng Ứng dụng (User Guide)

**Tên ứng dụng:** Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (Đề tài 13)  
**Nền tảng:** Desktop Application (Windows / Linux — Python + PySide6)

Tài liệu này hướng dẫn người dùng cuối sử dụng từng bước toàn bộ chức năng của phần mềm, từ mở ảnh, nâng cao chất lượng ảnh, phân đoạn Otsu, so sánh chỉ số định lượng, thống kê hàng loạt nhiều ảnh cho đến lưu kết quả và theo dõi nhật ký.

---

## 1. Khởi động ứng dụng

1. Mở **PowerShell** hoặc **Terminal** tại thư mục gốc của dự án (`BTL_XLAVTG`).
2. Kích hoạt môi trường ảo `.venv` (nếu đã tạo sẵn):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Khởi chạy ứng dụng:
   ```powershell
   python De13_BTL\main.py
   ```
4. Giao diện chính gồm 3 khu vực:
   - **Thanh công cụ phía trên:** Chọn ảnh/thư mục, Đặt lại, chọn phương pháp nâng cao, nút **Nâng cao ảnh**, **Phân đoạn Otsu**, cụm **Chạy thống kê** nhiều ảnh, **Lưu ảnh...** và **Xuất báo cáo...**.
   - **Khu vực so sánh 2 ảnh ở giữa:** bên trái là **Ảnh gốc**, bên phải là **Ảnh sau nâng cao** (kéo thanh chia ở giữa để thay đổi tỷ lệ).
   - **4 Tab phân tích phía dưới:** *Biểu đồ Histogram*, *Phân đoạn Otsu & So sánh*, *Bảng so sánh chi tiết*, và *Nhật ký xử lý (Lịch sử)*.

---

## 2. Bước 1 — Mở ảnh đầu vào

Có **3 cách** mở ảnh:
- **Cách 1 (Nút công cụ):** Nhấn **Chọn ảnh/ tệp** → chọn **Chọn ảnh...**.
- **Cách 2 (Phím tắt / Menu):** Vào **Tệp → Mở ảnh...** hoặc nhấn `Ctrl + O`.
- **Cách 3 (Kéo thả):** Kéo trực tiếp tệp ảnh từ Windows Explorer thả vào khung **Ảnh gốc** bên trái.

**Định dạng hỗ trợ:** PNG (bao gồm ảnh PNG có nền trong suốt RGBA — tự động ghép trên nền trắng sạch), JPG/JPEG/JFIF, BMP, TIFF, WEBP, GIF, ICO, TGA, PPM/PGM/PBM, PCX, PSD, DDS, QOI (và HEIC/HEIF khi cài thêm `pillow-heif`). Hỗ trợ đầy đủ tên tệp và đường dẫn tiếng Việt có dấu.

**Thao tác xem ảnh:**
- Tích chọn **Xem ảnh xám** trên thanh tiêu đề từng khung để chuyển giữa chế độ ảnh màu và ảnh mức xám.
- **Nhấp đúp chuột** vào bất kỳ khung ảnh nào để mở cửa sổ phóng to chi tiết (`ZoomDialog`).

---

## 3. Bước 2 — Nâng cao chất lượng ảnh

1. Chọn 1 trong 4 thuật toán tại hộp chọn **Phương pháp**:
   - **Cân bằng histogram (Histogram Equalization):** Tái phân bố mức xám theo hàm phân bố tích lũy CDF; hiệu quả cho ảnh tối, mờ sương, tương phản thấp.
   - **Kéo giãn tương phản (Contrast Stretching):** Hiện thanh tham số tùy chỉnh khoảng đầu vào `[r_min, r_max]` và đầu ra `[s_min, s_max]`. Nhấn **Lấy Min-Max ảnh** để tự động điền khoảng thực tế của ảnh hiện tại.
   - **CLAHE (Cân bằng cục bộ):** Hiện thanh tham số `Clip Limit` (`1.0 .. 10.0`, mặc định `2.0`) và `Lưới ô` (`2×N .. 16×N`, mặc định `8×8`). Nhấn **Mặc định (2.0 / 8×8)** để khôi phục tham số chuẩn. Phù hợp với ảnh có nhiễu nền hoặc sáng tối cục bộ.
   - **Biến đổi Gamma (γ):** Hiện thanh trượt $\gamma \in [0.20, 3.50]$ cùng 3 preset nhanh: **Tăng sáng (0.6)**, **Gốc (1.0)**, **Giảm chói (1.6)**.
2. Nhấn **Nâng cao ảnh** (hoặc nút áp dụng tương ứng trên thanh tham số).
   - *Với ảnh màu:* hệ thống tự động xử lý trên kênh độ sáng **L** trong không gian màu **CIE LAB** rồi ghép lại kênh **A, B** để bảo toàn màu sắc tự nhiên.
3. Nhấn **Đặt lại** bất kỳ lúc nào để quay về ảnh gốc ban đầu.

---

## 4. Bước 3 — Quan sát Histogram & So sánh trước / sau

- **Tab "Biểu đồ Histogram":** Hiển thị song song phân bố 256 mức xám (`0..255`) của ảnh gốc và ảnh sau nâng cao. Khi đã chạy Otsu, đường nét đứt màu đỏ đánh dấu ngưỡng `T` sẽ xuất hiện trực tiếp trên cả hai biểu đồ.
- **Tab "Bảng so sánh chi tiết":**
  - **Bảng 1 (Chỉ số trọng tâm):** Độ tương phản ($\sigma$) & **CII**, Độ sắc nét (**Gradient**), **Entropy (H)**, Dải động `[min..max]`, Tỷ lệ bão hòa (**Clip %**), Độ lệch sáng (**AMBE**), **SSIM / PSNR**, tác động Otsu và **ĐÁNH GIÁ TỔNG HỢP** (`TỐT HƠN` / `TƯƠNG ĐƯƠNG` / `XẤU ĐI` kèm điểm $\Delta Q$).
  - **Bảng 2 (Thông số chi tiết):** Đầy đủ `min`, `max`, `range`, `mean`, `std`, `entropy` và các chỉ số phân đoạn Otsu / Ground Truth.

---

## 5. Bước 4 — Phân đoạn Otsu & Đối chiếu Ground Truth

1. Nhấn nút **Phân đoạn Otsu**. Ứng dụng tự động chuyển sang tab **Phân đoạn Otsu & So sánh** gồm 4 khung:
   - **Otsu - Ảnh gốc** và **Otsu - Sau nâng cao** (hiển thị ngưỡng $T$ và % diện tích đối tượng).
   - **Bản đồ sai khác phân đoạn:** *Trắng* (đối tượng chung), *Xanh lục* (đối tượng phát hiện thêm), *Đỏ cam* (vùng bị loại bỏ), *Xám than* (nền chung).
   - **Đường cong phương sai $\sigma^2(t)$:** So sánh đường cong phương sai giữa hai lớp trước và sau nâng cao.
   - *Lưu ý:* Với ảnh hoàn toàn đồng nhất (chỉ có 1 mức xám $c$), hệ thống trả về ngưỡng `T = c` và mặt nạ `0%` đối tượng vì không có ranh giới đối tượng/nền.
2. Đổi **Chế độ hiển thị** linh hoạt giữa: *Mặt nạ nhị phân (Binary Mask)*, *Phủ màu đối tượng (Color Overlay)*, và *Tách riêng đối tượng (Cutout)*.
3. *(Tùy chọn)* Nhấn **Nạp Ground Truth...** để đối chiếu với mặt nạ chuẩn nhị phân (tự động căn chỉnh kích thước) và xem mức cải thiện $\Delta \text{IoU}$ / $\Delta \text{Dice}$ tại Bảng 2. Nhấn **Xóa GT** để bỏ.

---

## 6. Bước 5 — Thống kê Thực nghiệm Nhiều Ảnh (Batch Benchmark)

Tính năng này chạy hoàn toàn trên luồng nền (`QThread`), giữ giao diện phản hồi mượt và cho phép hủy bất kỳ lúc nào:

1. Nhấn **Chọn ảnh/ tệp → Chọn thư mục ảnh (nhiều ảnh)...** (`Ctrl + Shift + O`). Có thể thử ngay với thư mục mẫu `De13_BTL/assets/1-30` (30 ảnh) hoặc `De13_BTL/assets/dataset_100` (100 ảnh).
2. Chọn phương pháp nâng cao mong muốn (nếu chọn *Kéo giãn tương phản*, tích/bỏ tích **Tự động Min-Max từng ảnh**).
3. Nhấn **Chạy thống kê**.
   - Thanh tiến độ hiển thị tiến trình thời gian thực; nhấn nút đỏ **Hủy thống kê** nếu muốn dừng sớm an toàn.
   - Nếu thư mục có tệp ảnh bị hỏng, ứng dụng tự động bỏ qua không crash và thông báo số tệp bỏ qua trên thanh trạng thái & nhật ký.
4. Xem kết quả tại **Bảng 3: Thống kê thực nghiệm nhiều ảnh**:
   - Quan sát 4 thẻ KPI tổng hợp toàn tập.
   - Dùng bộ lọc **Lọc** (*Tất cả ảnh*, *Chỉ ảnh tốt hơn*, *Chỉ ảnh xấu đi*, *Chỉ ảnh tương đương*).
   - **Nhấp đúp chuột** vào bất kỳ dòng nào để mở lại đúng ảnh và tham số đã chạy lên 2 khung phía trên.
5. Nhấn **Biểu đồ thống kê...** để mở cửa sổ biểu đồ; nhấn **So sánh cả 4 phương pháp (HE / Kéo giãn / CLAHE / Gamma)** để đối chiếu bất đồng bộ (có thanh tiến độ và nút **Hủy so sánh**), rồi nhấn **Lưu biểu đồ PNG...** để xuất hình 200 DPI.
6. Nhấn **Xuất CSV...** để xuất toàn bộ kết quả ra tệp `.csv` (UTF-8-BOM, mở trực tiếp không lỗi dấu trong Excel).

---

## 7. Bước 6 — Lưu Ảnh, Xuất Báo cáo & Nhật ký

- **Lưu ảnh (`Ctrl + S`):** Nhấn **Lưu ảnh...** và chọn thư mục đích (nên chọn thư mục trống/mới để tránh ghi đè lần chạy trước). Xuất 4 tệp PNG (chưa chạy Otsu) hoặc **9 tệp PNG** (đã chạy Otsu).
- **Xuất báo cáo (`.txt`):** Nhấn **Xuất báo cáo...** để lưu báo cáo định lượng đầy đủ (mặc định `BaoCao_DeTai13.txt`).
- **Nhật ký xử lý:** Mở tab **Nhật ký xử lý (Lịch sử)** để xem lịch sử thao tác trong ngày (lưu tại `De13_BTL/logs/history_YYYY-MM-DD.log`). Các nút **Tải lại lịch sử**, **Mở thư mục Log**, và **Xóa khung xem** (không xóa file log trên đĩa) hỗ trợ tra cứu và gửi log khi cần hỗ trợ kỹ thuật.

> Nếu gặp lỗi trong quá trình sử dụng, xem hướng dẫn xử lý sự cố chi tiết tại [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

