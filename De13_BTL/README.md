# Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (Đề tài 13)

Ứng dụng Desktop viết bằng **Python + PySide6** phục vụ phân tích biểu đồ mức xám (Histogram), nâng cao chất lượng ảnh (bảo toàn màu sắc trong không gian **CIE LAB**), phân đoạn ngưỡng tự động **Otsu**, so sánh định lượng trước/sau nâng cao và thống kê thực nghiệm hàng loạt trên tập nhiều ảnh.

Dự án được bổ sung bộ kiểm thử tự động (`unittest` + PySide6 headless), tài liệu hướng dẫn người dùng (`USER_GUIDE.md`), tài liệu xử lý sự cố chuẩn L1/L2/L3 (`TROUBLESHOOTING.md`) và báo cáo kiểm định kỹ thuật (`PROJECT_AUDIT.md`) để sẵn sàng làm Portfolio cho vị trí **Application Support / QA / Python Developer**.

---

## 1. Project Overview

Trong xử lý ảnh số và thị giác máy tính, ảnh đầu vào thường gặp các vấn đề như thiếu sáng, mờ sương, tương phản thấp hoặc ngược sáng, làm giảm khả năng quan sát trực quan cũng như độ chính xác của các bước phân đoạn phía sau.

Ứng dụng này cung cấp một môi trường trực quan trên máy tính để:
- Quan sát ảnh gốc và ảnh sau nâng cao song song (hỗ trợ cả ảnh màu và chế độ xem ảnh xám).
- Tự cài đặt toàn bộ các thuật toán xử lý ảnh cốt lõi bằng **NumPy** (không dùng `cv2.calcHist`, `cv2.equalizeHist`, hay `cv2.threshold(..., THRESH_OTSU)`).
- Đo lường khách quan mức độ cải thiện chất lượng ảnh và tác động lên phân đoạn Otsu thông qua hệ thống chỉ số định lượng (CII, AMBE, SSIM, PSNR, Entropy, Sharpness, Clipping Rate, IoU, Dice, và điểm tổng hợp $\Delta Q$).
- Ghi nhật ký lịch sử thao tác bền vững theo ngày (`logs/history_YYYY-MM-DD.log`) phục vụ truy vết và hỗ trợ vận hành.

---

## 2. Features

- **Đọc ảnh đa định dạng & Unicode:** Hỗ trợ mở qua hộp thoại (`Ctrl+O`), kéo thả trực tiếp vào khung ảnh, và đường dẫn tiếng Việt có dấu với cơ chế 3 tầng (`OpenCV` → `Pillow` → `Qt QImage`).
- **Hiển thị ảnh màu & ảnh xám:** Widget `ImageCanvas` giữ đúng tỷ lệ khung hình, chuyển đổi độc lập chế độ xem ảnh màu/ảnh xám cho từng khung, nhấp đúp để phóng to (`ZoomDialog`).
- **Tính & trực quan hóa Histogram:** Vẽ song song Histogram 256 mức xám trước/sau nâng cao và tự động đánh dấu vị trí ngưỡng Otsu $T$ trên biểu đồ.
- **4 phương pháp nâng cao chất lượng ảnh (xử lý kênh $L$ trong CIE LAB cho ảnh màu):**
  1. Cân bằng Histogram toàn cục (**Histogram Equalization**).
  2. Kéo giãn tương phản tuyến tính (**Contrast Stretching**) với thanh tham số `[r_min, r_max] → [s_min, s_max]` và nút tự lấy Min-Max ảnh.
  3. Cân bằng Histogram thích nghi giới hạn tương phản (**CLAHE**) tùy chỉnh `Clip Limit` và `Tile Grid`.
  4. Biến đổi hàm mũ **Gamma** ($\gamma \in [0.20, 3.50]$) kèm 3 preset nhanh.
- **Phân đoạn Otsu & So sánh mặt nạ:**
  - Tự tính ngưỡng tối ưu $T$ và vẽ đường cong phương sai giữa hai lớp $\sigma_B^2(t)$ cho cả ảnh gốc và ảnh sau nâng cao.
  - 3 chế độ hiển thị: *Mặt nạ nhị phân*, *Phủ màu đối tượng (Overlay + Contour)*, *Tách riêng đối tượng (Cutout)*.
  - Sinh **Bản đồ sai khác (Difference Map)** và hỗ trợ nạp **Ground Truth** để đo $\Delta \text{IoU}$ / $\Delta \text{Dice}$.
- **Bảng so sánh chi tiết & Đánh giá chất lượng:** Bảng chỉ số trọng tâm (CII, Gradient, Entropy, Dynamic Range, Clipping, AMBE, SSIM, PSNR, kết luận `TỐT HƠN / TƯƠNG ĐƯƠNG / XẤU ĐI`) và bảng thông số đầy đủ.
- **Thống kê thực nghiệm hàng loạt (Batch Benchmark):** Chạy xử lý đa luồng trên thư mục nhiều ảnh (`Ctrl+Shift+O`), lọc kết quả, nhấp đúp mở lại đúng tham số, mở hộp thoại **Biểu đồ thống kê & So sánh 4 phương pháp** (xuất PNG 200 DPI), và xuất bảng `.csv` (UTF-8-BOM).
- **Lưu ảnh, Xuất báo cáo & Nhật ký:** Xuất 4–9 ảnh PNG (`Ctrl+S`), xuất báo cáo `.txt` UTF-8 và lưu log thao tác tự động theo ngày trong `De13_BTL/logs/`.

---

## 3. Technology Stack

| Thành phần | Công nghệ / Thư viện | Phiên bản kiểm chứng (`.venv`) | Vai trò |
| :--- | :--- | :--- | :--- |
| Ngôn ngữ | Python | `3.12.9` | Runtime chính |
| Giao diện Desktop | PySide6 (Qt 6) | `6.12.0` | Cửa sổ chính, custom canvas, splitter, bảng, dialog |
| Tính toán mảng & Thuật toán | NumPy | `2.5.4` | Cài đặt 100% thuật toán Histogram, Stretch, HE, CLAHE, Gamma, Otsu |
| Xử lý ảnh & Không gian màu | OpenCV (`opencv-python`) | `5.0.0.93` | Đọc/ghi ảnh, chuyển đổi `BGR↔LAB`, `BGR↔GRAY`, `GaussianBlur`, `findContours` |
| Trực quan hóa đồ thị | Matplotlib (`backend_qtagg`) | `3.11.2` | Vẽ Histogram, đường cong $\sigma_B^2(t)$, biểu đồ thống kê Batch |
| Đọc ảnh dự phòng | Pillow (`PIL`) | `13.0.0` | Fallback đọc GIF/ICO/TGA/PSD/EXIF (chưa liệt kê trong `requirements.txt`, nên cài bổ sung) |
| Kiểm thử | `unittest` (Standard Library) | Built-in | Kiểm thử thuật toán, trường hợp biên và GUI offscreen |

---

## 4. Architecture

Ứng dụng hiện được tổ chức theo kiến trúc **Desktop Monolith (Single-module MVC-style)** trong `De13_BTL/main.py` (4.038 dòng), tách logic thành 4 lớp rõ rệt:

```text
De13_BTL/
├── main.py                        # Toàn bộ ứng dụng (I/O, Algorithms, Metrics, Custom Widgets, MainWindow)
├── requirements.txt               # Thư viện phụ thuộc cốt lõi
├── README.md                      # Tài liệu tổng quan dự án
├── USER_GUIDE.md                  # Hướng dẫn sử dụng từng bước cho người dùng cuối
├── TROUBLESHOOTING.md             # Tài liệu xử lý sự cố & phân cấp hỗ trợ L1/L2/L3
├── PROJECT_AUDIT.md               # Báo cáo khảo sát, kiểm thử & kiểm định kỹ thuật
├── tests/
│   ├── test_app.py                # 30 test cases tự động (Unit + Edge Cases + Headless GUI)
│   └── TEST_CASES.md              # Ma trận kịch bản & kết quả kiểm thử thực tế
├── docs/
│   └── screenshots/               # Ảnh chụp thực tế giao diện ứng dụng
├── assets/                        # Icon, ảnh mẫu và bộ dữ liệu thử nghiệm (1-30, dataset_100)
└── logs/                          # Nhật ký thao tác theo ngày (history_YYYY-MM-DD.log)
```

**Luồng xử lý dữ liệu chính:**
```mermaid
flowchart LR
    A["Input Image / Folder"] --> B["read_image_universal()<br/>(OpenCV → Pillow → QImage)"]
    B --> C["Cache Gray + Hist + CIE LAB"]
    C --> D["Enhancement Engine<br/>(HE / Stretch / CLAHE / Gamma trên kênh L)"]
    D --> E["Metrics & Verdict<br/>(CII, AMBE, SSIM, PSNR, ΔQ)"]
    D --> F["Otsu Engine<br/>(T, Mask, σ²_B(t), IoU, Dice, DiffMap)"]
    E --> G["UI Views & Exports<br/>(Canvas, Plots, Tables, PNG/TXT/CSV, Daily Logs)"]
    F --> G
```

---

## 5. Algorithms

Toàn bộ thuật toán chính được tự cài đặt bằng **NumPy** trong `De13_BTL/main.py`:

1. **Tính Histogram 256 mức xám (`calculate_histogram`, dòng 134):**
   $$h(r_k) = n_k, \quad k \in \{0, \dots, 255\}$$
   Tối ưu bằng `np.bincount(gray_image.ravel(), minlength=256)[:256]`.

2. **Kéo giãn tương phản tuyến tính (`contrast_stretch`, dòng 142):**
   $$s = \text{clip}\left(\frac{r - r_{\min}}{r_{\max} - r_{\min}} \cdot (s_{\max} - s_{\min}) + s_{\min},\; 0,\; 255\right)$$
   Thực thi bằng bảng tra 256 phần tử (LUT). *(Xem mục Known Limitations về hành vi clip khi đặt `s_min`/`s_max` tùy chỉnh).*

3. **Cân bằng Histogram (`histogram_equalization`, dòng 164):**
   $$s_k = \text{round}\left(\frac{\text{CDF}(k) - \text{CDF}_{\min}}{N - \text{CDF}_{\min}} \times 255\right)$$

4. **CLAHE cục bộ (`clahe_enhance`, dòng 196):**
   Chia ảnh thành lưới `tile_grid × tile_grid`, cắt đỉnh histogram vượt `clip_limit`, tái phân phối phần dư đều trên 256 mức và nội suy song tuyến tính (bilinear interpolation) giữa 4 ô lân cận.

5. **Biến đổi Gamma (`gamma_correction`, dòng 183):**
   $$s = \text{round}\left(255 \cdot \left(\frac{r}{255}\right)^\gamma\right)$$

6. **Bảo toàn màu sắc trên ảnh màu (`enhance_color_image`, dòng 343):**
   Chuyển đổi `BGR → CIE LAB`, áp dụng thuật toán nâng cao chỉ trên kênh độ sáng `L`, giữ nguyên kênh sắc độ `A, B`, sau đó chuyển ngược `LAB → BGR`.

7. **Phân đoạn ngưỡng Otsu (`otsu_threshold_full`, dòng 300):**
   Tối đa hóa phương sai giữa hai lớp:
   $$\sigma_B^2(t) = \frac{[\mu_T \cdot \omega_0(t) - \mu(t)]^2}{\omega_0(t) \cdot (1 - \omega_0(t))}, \quad T = \arg\max_{t} \sigma_B^2(t)$$

8. **Đánh giá định lượng (`compute_pair_quality_metrics`, `compute_mask_metrics`, `evaluate_enhancement_outcome`):**
   Tính MSE, PSNR, SSIM (cửa sổ Gaussian $11 \times 11$), AMBE, CII, IoU (Jaccard), Dice (F1) và điểm tổng hợp $\Delta Q$.

---

## 6. Installation

Yêu cầu hệ thống: **Python 3.10+** (đã kiểm chứng trên **Python 3.12.9** trên Windows).

```powershell
# 1. Di chuyển vào thư mục dự án
cd BTL_XLAVTG

# 2. Tạo và kích hoạt môi trường ảo (nếu chưa có .venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt các thư viện bắt buộc
pip install -r De13_BTL\requirements.txt

# 4. Cài đặt Pillow (khuyến nghị cho đọc ảnh đa định dạng GIF/ICO/TGA/PSD/EXIF)
pip install pillow

# 5. (Tùy chọn) Hỗ trợ ảnh Apple HEIC/HEIF
pip install pillow-heif
```

---

## 7. Usage

Khởi chạy ứng dụng từ thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe De13_BTL\main.py
```

Luồng thao tác nhanh:
1. Nhấn **Chọn ảnh/ tệp → Chọn ảnh...** (`Ctrl+O`) hoặc kéo thả ảnh vào khung bên trái.
2. Chọn phương pháp (**Cân bằng histogram**, **Kéo giãn tương phản**, **CLAHE**, hoặc **Biến đổi Gamma**) → nhấn **Nâng cao ảnh**.
3. Xem biểu đồ tại tab **Biểu đồ Histogram** và chỉ số định lượng tại tab **Bảng so sánh chi tiết**.
4. Nhấn **Phân đoạn Otsu** để phân tích ngưỡng $T$, đường cong $\sigma_B^2(t)$, bản đồ sai khác và IoU/Dice.
5. Nhấn **Lưu ảnh...** (`Ctrl+S`) hoặc **Xuất báo cáo...** để lưu kết quả.

Xem hướng dẫn chi tiết từng bước tại [`USER_GUIDE.md`](USER_GUIDE.md) và hướng dẫn xử lý sự cố tại [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

---

## 8. Testing

Bộ kiểm thử tự động nằm tại [`De13_BTL/tests/test_app.py`](tests/test_app.py) gồm **30 test cases** bao phủ:
- Mở ảnh hợp lệ, đường dẫn tiếng Việt Unicode, fallback Pillow và 5 trường hợp tệp ảnh không hợp lệ (không tồn tại, 0 byte, văn bản giả PNG, đường dẫn thư mục, JPEG cắt cụt).
- Kiểm chứng toán học đối chiếu chuẩn OpenCV cho Histogram và Otsu, kiểm thử Contrast Stretching, HE, CLAHE, Gamma, bảo toàn màu CIE LAB và các trường hợp biên (ảnh đồng nhất, ảnh `1×1`, ảnh `2×2`, mảng rỗng).
- Kiểm thử tích hợp GUI PySide6 ở chế độ headless (`QT_QPA_PLATFORM=offscreen`): mở ảnh màu/xám, xử lý ảnh hỏng, áp dụng 4 phương pháp, Otsu + 3 chế độ xem + Ground Truth, lưu 9 tệp PNG, xuất báo cáo `.txt`, chạy Batch Benchmark có lẫn ảnh hỏng và xuất `.csv`.

Cách chạy kiểm thử:

```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
```

**Kết quả thực thi thực tế:** **29 PASS / 1 FAIL** (30 test cases chạy trong `12.532s`).  
Test case **FAIL (`TC-12`)** đã phát hiện lỗi thực tế trong `contrast_stretch()` khi người dùng tùy chỉnh `s_min`/`s_max`. Xem chi tiết tại [`tests/TEST_CASES.md`](tests/TEST_CASES.md) và [`PROJECT_AUDIT.md`](PROJECT_AUDIT.md).

---

## 9. Screenshots

Các ảnh chụp dưới đây được ghi trực tiếp từ ứng dụng đang chạy với ảnh mẫu `assets/sample_test.png`:

### Giao diện chính & Biểu đồ Histogram (Trước / Sau Cân bằng Histogram)
![Giao diện chính và Biểu đồ Histogram](docs/screenshots/01_main_histogram.png)

### Tab Phân đoạn Otsu & Bản đồ sai khác + Đường cong phương sai $\sigma^2(t)$
![Phân đoạn Otsu và so sánh mặt nạ](docs/screenshots/02_otsu_segmentation.png)

### Tab Bảng so sánh chi tiết (Bảng 1 trọng tâm & Bảng 2 thông số đầy đủ)
![Bảng so sánh chi tiết các chỉ số định lượng](docs/screenshots/03_comparison_tables.png)

---

## 10. Known Limitations

Các giới hạn và vấn đề kỹ thuật đã được xác nhận trong quá trình kiểm định (chi tiết đầy đủ tại [`PROJECT_AUDIT.md`](PROJECT_AUDIT.md)):

1. **Lỗi giới hạn clip trong `contrast_stretch()` (`TC-12` FAIL):** Khi người dùng thiết lập khoảng đầu ra `[s_min, s_max]` hẹp hơn `[0, 255]` đồng thời thu hẹp `[r_min, r_max]`, bảng tra `lut` đang clip theo `[0.0, 255.0]` thay vì `[out_low, out_high]`, khiến các pixel nằm ngoài `[r_min, r_max]` bị đẩy ra `0` hoặc `255` thay vì dừng tại `s_min` / `s_max`.
2. **Trường hợp biên ảnh đồng nhất trong Otsu (`otsu_threshold_full`):** Với ảnh chỉ có 1 mức xám đồng nhất $> 0$ (ví dụ toàn `128`), `np.argmax(variance)` trả `T = 0`, dẫn đến mặt nạ đánh dấu 100% là đối tượng.
3. **Thiếu `pillow` trong `requirements.txt`:** `main.py` sử dụng Pillow làm tầng đọc dự phòng, nhưng `requirements.txt` chưa liệt kê `pillow`.
4. **Tác vụ Batch chạy trên luồng giao diện chính:** `run_batch_benchmark()` và `_compare_all_methods_on_folder()` dùng `ThreadPoolExecutor` nhưng vòng lặp gom kết quả nằm trên Main Thread (chưa dùng `QThread` và chưa có nút Hủy), có thể gây đơ tạm thời với thư mục rất lớn; các tệp ảnh lỗi trong thư mục bị bỏ qua im lặng không hiển thị số lượng bỏ qua.
5. **Lưu ảnh ghi đè im lặng & Báo cáo kết luận tĩnh:** `save_results()` luôn ghi đè 4–9 tệp tên cố định (`01_anh_goc.png`...); mục 3 trong `export_report()` in nhận xét học thuật cố định không thay đổi theo phương pháp hoặc kết quả thực tế.
6. **Kiến trúc một tệp lớn (`main.py` 4.038 dòng):** Chưa tách thành các module độc lập (`algorithms/`, `ui/`, `services/`), gây khó bảo trì khi mở rộng.
7. **Hỗ trợ nền tảng:** Nút **Mở thư mục Log** mới hỗ trợ Windows (`os.startfile`) và Linux (`xdg-open`), chưa hỗ trợ macOS (`open`).
