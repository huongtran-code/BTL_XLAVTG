# Hướng dẫn Sử dụng Ứng dụng (User Guide)

**Tên ứng dụng:** Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (Đề tài 13)  
**Nền tảng:** Desktop Application (Windows / Linux — Python + PySide6)

Tài liệu này hướng dẫn người dùng sử dụng từng bước toàn bộ chức năng đang có của phần mềm, từ mở ảnh, nâng cao chất lượng ảnh, phân đoạn Otsu, so sánh chỉ số định lượng, thống kê hàng loạt nhiều ảnh cho đến lưu kết quả và xuất báo cáo.

---

## 1. Khởi động ứng dụng

1. Mở **PowerShell** hoặc **Terminal** tại thư mục gốc của dự án (`BTL_XLAVTG`).
2. Kích hoạt môi trường ảo `.venv` (nếu có):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Chạy ứng dụng:
   ```powershell
   python De13_BTL\main.py
   ```
4. Cửa sổ chính xuất hiện với 3 khu vực chính:
   - **Thanh công cụ phía trên:** Chọn ảnh/thư mục, đặt lại, chọn phương pháp nâng cao, nút **Nâng cao ảnh**, nút **Phân đoạn Otsu**, cụm thống kê nhiều ảnh, nút **Lưu ảnh...** và **Xuất báo cáo...**.
   - **Khu vực so sánh 2 ảnh ở giữa:** bên trái là **Ảnh gốc**, bên phải là **Ảnh sau nâng cao** (có thể kéo thanh chia để đổi tỷ lệ khung).
   - **4 Tab phân tích phía dưới:**
     1. *Biểu đồ Histogram*
     2. *Phân đoạn Otsu & So sánh*
     3. *Bảng so sánh chi tiết*
     4. *Nhật ký xử lý (Lịch sử)*

---

## 2. Bước 1 — Mở ảnh đầu vào

Bạn có thể nạp ảnh theo **3 cách**:

- **Cách 1 (Nút công cụ):** Nhấn **Chọn ảnh/ tệp** → chọn **Chọn ảnh...** → duyệt chọn tệp ảnh.
- **Cách 2 (Phím tắt / Menu):** Chọn menu **Tệp → Mở ảnh...** hoặc nhấn `Ctrl + O`.
- **Cách 3 (Kéo thả):** Kéo trực tiếp tệp ảnh từ Windows Explorer và thả vào khung **Ảnh gốc** bên trái.

**Định dạng hỗ trợ:** PNG, JPG/JPEG/JFIF, BMP, TIFF, WEBP, GIF, ICO, TGA, PPM/PGM/PBM, PCX, PSD, DDS, QOI (và AVIF/HEIC/HEIF nếu đã cài thêm `pillow-heif`). Hỗ trợ đầy đủ tên tệp và đường dẫn tiếng Việt có dấu.

**Sau khi mở ảnh thành công:**
- Khung **Ảnh gốc** hiển thị ảnh màu giữ nguyên tỷ lệ khung hình, góc phải tiêu đề hiển thị kích thước & số kênh (ví dụ `1200 × 800 px • RGB (3 kênh)`).
- Dòng chân khung hiển thị nhanh dải mức xám `[min..max]`, trung bình và độ lệch chuẩn $\sigma$.
- Tab **Biểu đồ Histogram** tự động vẽ phân bố 256 mức xám của ảnh gốc.
- Tích chọn ô **Xem ảnh xám** trên tiêu đề khung **Ảnh gốc** hoặc **Ảnh sau nâng cao** nếu muốn xem chế độ thang xám; bỏ tích để trở về ảnh màu.
- **Nhấp đúp chuột** vào bất kỳ khung ảnh nào để mở cửa sổ phóng to (`ZoomDialog`).

---

## 3. Bước 2 — Nâng cao chất lượng ảnh

1. Tại danh sách **Phương pháp** trên thanh công cụ, chọn 1 trong 4 thuật toán:
   - **Cân bằng histogram (Histogram Equalization):** Tái phân bố mức xám theo hàm phân bố tích lũy CDF. Phù hợp với ảnh thiếu sáng, mờ sương, dải xám hẹp.
   - **Kéo giãn tương phản (Contrast Stretching):** Khi chọn phương pháp này, thanh tham số tùy chỉnh sẽ xuất hiện gồm:
     - *Khoảng mức xám đầu vào:* `r_min` (`0..254`) và `r_max` (`1..255`).
     - *Khoảng mức xám đầu ra:* `s_min` (`0..254`) và `s_max` (`1..255`).
     - Có thể kéo thanh trượt hoặc nhập số trực tiếp; bấm **Lấy Min-Max ảnh** để tự động điền khoảng `[min, max]` thực tế của ảnh hiện tại.
   - **CLAHE (Cân bằng cục bộ):** Thanh tham số xuất hiện gồm:
     - *Clip Limit* (`1.0 .. 10.0`, mặc định `2.0`): giới hạn cắt đỉnh histogram để không khuếch đại nhiễu.
     - *Lưới ô (Tile Grid)* (`2×N .. 16×N`, mặc định `8×8`): kích thước lưới chia ô cục bộ.
     - Bấm **Mặc định (2.0 / 8×8)** để đưa về cấu hình chuẩn.
   - **Biến đổi Gamma (γ):** Thanh tham số xuất hiện gồm thanh trượt $\gamma \in [0.20, 3.50]$ và 3 nút chọn nhanh: **Tăng sáng (0.6)**, **Gốc (1.0)**, **Giảm chói (1.6)**.
2. Nhấn **Nâng cao ảnh** (hoặc nút áp dụng tương ứng trên thanh tham số).

> **Lưu ý về ảnh màu:** Với ảnh màu 3 kênh, phần mềm tự động chuyển sang không gian màu **CIE LAB**, chỉ xử lý trên kênh độ sáng **L (Lightness)** rồi ghép lại kênh màu **A, B** để giữ màu sắc tự nhiên, không bị biến màu.

3. Để hủy kết quả nâng cao và quay về ảnh gốc ban đầu, nhấn nút **Đặt lại**.

---

## 4. Bước 3 — Quan sát Histogram & So sánh trước / sau

### 4.1. Tab "Biểu đồ Histogram"
- Hiển thị song song **Histogram ảnh gốc** (trái) và **Histogram ảnh sau nâng cao** (phải) trên 256 mức xám `0..255`.
- Sau khi chạy **Phân đoạn Otsu**, đường nét đứt màu đỏ kèm nhãn `T = ...` sẽ xuất hiện trực tiếp trên cả hai đồ thị histogram để dễ quan sát vị trí ngưỡng cắt.

### 4.2. Tab "Bảng so sánh chi tiết"
- **Bảng 1 — Chỉ số trọng tâm tạo sự khác biệt:**
  - Hiển thị Độ tương phản ($\sigma$) & hệ số cải thiện **CII**, Độ sắc nét biên (**Gradient**), **Entropy (H)**, Dải động `[min..max]`, Tỷ lệ bão hòa sáng/tối (**Clip %**), Độ lệch sáng trung bình (**AMBE**), Tương đồng cấu trúc (**SSIM / PSNR**), tác động lên Otsu và **ĐÁNH GIÁ TỔNG HỢP CHẤT LƯỢNG** (`TỐT HƠN` / `TƯƠNG ĐƯƠNG` / `XẤU ĐI` kèm điểm $\Delta Q$).
- **Bảng 2 — Thông số phân bố & phân đoạn chi tiết:**
  - Liệt kê chi tiết `min`, `max`, `range`, `mean`, `std`, `entropy` và toàn bộ các chỉ số Otsu (ngưỡng $T$, tỷ lệ đối tượng %, IoU, Dice, % sai khác, số pixel thêm mới / loại bỏ / đồng thuận).

---

## 5. Bước 4 — Phân đoạn Otsu & So sánh mặt nạ

1. Sau khi mở ảnh (và tùy chọn nâng cao ảnh), nhấn nút **Phân đoạn Otsu**.
2. Ứng dụng tự động chuyển sang tab **Phân đoạn Otsu & So sánh** và hiển thị 4 khung:
   - **Otsu - Ảnh gốc** (kèm ngưỡng $T$ và % diện tích đối tượng).
   - **Otsu - Sau nâng cao** (kèm ngưỡng $T$ và % diện tích đối tượng).
   - **Bản đồ sai khác phân đoạn (Difference Map):**
     - *Trắng:* Đối tượng đồng thuận ở cả hai ảnh.
     - *Xanh lục:* Vùng đối tượng mới được phát hiện thêm sau nâng cao.
     - *Đỏ cam:* Vùng bị loại bỏ sau nâng cao.
     - *Xám than:* Vùng nền chung.
   - **Đường cong phương sai $\sigma^2(t)$:** So sánh đường cong phương sai giữa hai lớp trước và sau nâng cao kèm điểm cực đại tại ngưỡng tối ưu $T$.
3. Thay đổi **Chế độ hiển thị** tại hộp chọn phía trên:
   - *Mặt nạ nhị phân (Binary Mask)*
   - *Phủ màu đối tượng (Color Overlay)* kèm đường viền
   - *Tách riêng đối tượng (Cutout)* trên nền tối
4. *(Tùy chọn)* **Đối chiếu Ground Truth:**
   - Nhấn **Nạp Ground Truth...** và chọn tệp mặt nạ chuẩn nhị phân (nếu khác kích thước, phần mềm tự động co giãn theo ảnh gốc bằng nội suy lân cận gần nhất).
   - Tab **Bảng so sánh chi tiết (Bảng 2)** sẽ tự động bổ sung 2 dòng **IoU so với Ground Truth** và **Dice so với Ground Truth** để đánh giá mức cải thiện $\Delta \text{IoU}$.
   - Nhấn **Xóa GT** để bỏ mặt nạ chuẩn.

---

## 6. Bước 5 — Thống kê thực nghiệm nhiều ảnh (Batch Benchmark)

Tính năng này cho phép đánh giá nhanh một phương pháp trên cả thư mục ảnh (ví dụ bộ 100 ảnh mẫu `De13_BTL/assets/dataset_100` hoặc bộ 30 ảnh `De13_BTL/assets/1-30`):

1. Nhấn **Chọn ảnh/ tệp → Chọn thư mục ảnh (nhiều ảnh)...** (hoặc nhấn `Ctrl + Shift + O`).
2. Chọn phương pháp muốn đánh giá ở danh sách **Phương pháp** (nếu chọn *Kéo giãn tương phản*, có thể tích/bỏ tích **Tự động Min-Max từng ảnh**).
3. Nhấn **Chạy thống kê**.
4. Tab **Bảng so sánh chi tiết** mở rộng thêm **Bảng 3: Thống kê thực nghiệm nhiều ảnh** gồm:
   - 4 thẻ tóm tắt KPI: tỷ lệ *Tốt hơn / Xấu đi / Tương đương*, trung bình độ sáng ($\mu$), trung bình tương phản ($\sigma$), trung bình Entropy ($H$) & SSIM.
   - Bảng chi tiết từng ảnh. Dùng ô **Lọc** trên thanh công cụ để lọc nhanh *Tất cả ảnh*, *Chỉ ảnh tốt hơn*, *Chỉ ảnh xấu đi*, hoặc *Chỉ ảnh tương đương*.
   - **Nhấp đúp chuột** vào bất kỳ dòng ảnh nào trong Bảng 3 để nạp ngay ảnh đó lên 2 khung phía trên cùng đúng tham số đã chạy.
5. Nhấn **Biểu đồ thống kê...** để xem biểu đồ phân bố chất lượng & phân tán $\sigma$, bấm **So sánh cả 4 phương pháp (HE / Kéo giãn / CLAHE / Gamma)** để đối chiếu trực tiếp 4 thuật toán trên cùng thư mục, và bấm **Lưu biểu đồ PNG...** để xuất hình 200 DPI.
6. Nhấn **Xuất CSV...** để xuất toàn bộ kết quả thực nghiệm ra tệp `.csv` (UTF-8-BOM, mở trực tiếp bằng Excel).

---

## 7. Bước 6 — Lưu ảnh kết quả, Xuất báo cáo & Xem Nhật ký

### 7.1. Lưu ảnh kết quả (`Ctrl + S`)
1. Nhấn **Lưu ảnh...** và chọn thư mục đích (nên chọn thư mục trống hoặc tạo thư mục mới để tránh ghi đè kết quả cũ).
2. Phần mềm xuất ra 4 tệp PNG (nếu chưa chạy Otsu) hoặc **9 tệp PNG** (nếu đã chạy Otsu):
   - `01_anh_goc.png`, `02_anh_sau_nang_cao.png`
   - `03_anh_goc_xam.png`, `04_anh_sau_nang_cao_xam.png`
   - `05_otsu_mat_na_goc.png`, `06_otsu_mat_na_sau_nang_cao.png`
   - `07_otsu_bando_sai_khac.png`
   - `08_otsu_tach_doi_tuong_goc.png`, `09_otsu_tach_doi_tuong_sau_nang_cao.png`

### 7.2. Xuất báo cáo tổng hợp (`.txt`)
1. Nhấn **Xuất báo cáo...**, chọn đường dẫn lưu tệp (mặc định `BaoCao_DeTai13.txt`).
2. Tệp báo cáo chứa toàn bộ thông số thống kê mức xám, chỉ số chất lượng cặp ảnh (CII, AMBE, SSIM, PSNR, $\Delta Q$), kết quả Otsu và Ground Truth (nếu có).

### 7.3. Xem Nhật ký xử lý
- Mở tab **Nhật ký xử lý (Lịch sử)** để theo dõi toàn bộ thao tác kèm thời gian thực hiện.
- Nhật ký được lưu tự động theo ngày tại `De13_BTL/logs/history_YYYY-MM-DD.log`.
- Sử dụng các nút **Tải lại lịch sử**, **Mở thư mục Log**, hoặc **Xóa khung xem** (chỉ làm trống khung hiển thị, không xóa tệp log trên đĩa).

