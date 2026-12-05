# ImageLab — Tính Histogram và Nâng cao Chất lượng Ảnh bằng Histogram (Đề tài 13)

Ứng dụng Desktop viết bằng **Python + PySide6** phục vụ phân tích biểu đồ mức xám (Histogram), nâng cao chất lượng ảnh (bảo toàn màu sắc trong không gian **CIE LAB**), phân đoạn ngưỡng tự động **Otsu**, so sánh định lượng trước/sau nâng cao và thống kê thực nghiệm hàng loạt bất đồng bộ (`QThread`) trên tập nhiều ảnh.

Dự án được chuẩn hóa theo tiêu chuẩn **Application Support / QA / Maintenance Portfolio**, bao gồm:
- Bộ **40 kiểm thử tự động** (`unittest` + PySide6 headless) đạt **40/40 PASS** kèm kiểm chứng giao diện Windows thật.
- **Troubleshooting Runbook (L1/L2/L3)** ([`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)) với Triage Checklist, Health Check và Escalation Matrix.
- **Hướng dẫn người dùng cuối** ([`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)).
- **Báo cáo Kiểm định, Test Matrix & Root Cause Analysis** ([`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md)) ghi nhận đầy đủ vòng đời xử lý 5 lỗi ưu tiên (`BUG-01..04`, `BUG-07`) và backlog còn lại.

---

## 1. Project Overview

Trong xử lý ảnh số và thị giác máy tính, ảnh đầu vào thường bị thiếu sáng, mờ sương, tương phản thấp hoặc ngược sáng, ảnh hưởng trực tiếp tới khả năng quan sát và độ chính xác phân đoạn.

Ứng dụng cung cấp môi trường trực quan trên máy tính nhằm:
- So sánh song song ảnh gốc và ảnh sau nâng cao (hỗ trợ ảnh màu, ảnh PNG nền trong suốt RGBA, và chế độ xem ảnh xám độc lập).
- Tự cài đặt 100% thuật toán cốt lõi bằng **NumPy** (không dùng `cv2.calcHist`, `cv2.equalizeHist`, hay `cv2.threshold(..., THRESH_OTSU)`).
- Đo lường khách quan chất lượng nâng cao và tác động lên phân đoạn Otsu thông qua các chỉ số định lượng (CII, AMBE, SSIM, PSNR, Entropy, Sharpness, Clipping Rate, IoU, Dice, và điểm tổng hợp $\Delta Q$).
- Đảm bảo khả năng vận hành và hỗ trợ kỹ thuật thực tế: nhật ký hằng ngày (`logs/history_YYYY-MM-DD.log`), xử lý hàng loạt không treo giao diện (`QThread` + nút hủy), và kiểm thử sức khỏe nhanh bằng 1 lệnh CLI.

---

## 2. Features

- **Đọc ảnh đa định dạng, Unicode & Alpha-safe:** Mở qua hộp thoại (`Ctrl+O`), kéo thả trực tiếp vào khung ảnh, hỗ trợ đường dẫn tiếng Việt với pipeline 3 tầng (`OpenCV` → `Pillow` → `Qt QImage`); ghép nền trắng `(255, 255, 255)` nhất quán cho ảnh PNG RGBA có độ trong suốt.
- **Hiển thị ảnh màu & ảnh xám:** Widget `ImageCanvas` bảo toàn tỷ lệ khung hình, chuyển đổi độc lập chế độ xem ảnh màu/xám, nhấp đúp phóng to (`ZoomDialog`).
- **Tính & trực quan hóa Histogram:** Vẽ song song Histogram 256 mức xám trước/sau nâng cao và đánh dấu trực tiếp đường ngưỡng Otsu $T$.
- **4 phương pháp nâng cao chất lượng ảnh (trên kênh $L$ của CIE LAB đối với ảnh màu):**
  1. **Cân bằng Histogram** (*Histogram Equalization*).
  2. **Kéo giãn tương phản tuyến tính** (*Contrast Stretching*) với thanh tham số `[r_min, r_max] → [s_min, s_max]`, kẹp đúng biên đầu ra và nút tự động Min-Max.
  3. **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) tùy chỉnh `Clip Limit` và `Tile Grid`.
  4. **Biến đổi Gamma** ($\gamma \in [0.20, 3.50]$) kèm 3 preset nhanh.
- **Phân đoạn Otsu & So sánh mặt nạ:**
  - Tự tối ưu ngưỡng $T$, xử lý an toàn trường hợp biên ảnh rỗng và ảnh đồng nhất (`min == max`), vẽ đường cong phương sai $\sigma_B^2(t)$.
  - 3 chế độ hiển thị (*Binary Mask*, *Color Overlay + Contour*, *Cutout*), **Bản đồ sai khác 4 màu**, hỗ trợ nạp **Ground Truth** tính $\Delta \text{IoU}$ / $\Delta \text{Dice}$.
- **Bảng so sánh chi tiết & Đánh giá định lượng:** Bảng 1 (chỉ số trọng tâm + kết luận `TỐT HƠN / TƯƠNG ĐƯƠNG / XẤU ĐI`) và Bảng 2 (thông số phân bố & phân đoạn đầy đủ).
- **Thống kê hàng loạt bất đồng bộ (`QThread`):** Chạy nền ngoài Main UI Thread (`Ctrl+Shift+O`) với thanh tiến độ, nút **Hủy thống kê / Hủy so sánh**, đếm số tệp ảnh hỏng bỏ qua (`skipped`), hộp thoại **Biểu đồ thống kê & So sánh 4 phương pháp** (xuất PNG 200 DPI) và xuất `.csv` (UTF-8-BOM).
- **Lưu kết quả & Nhật ký vận hành:** Xuất 4–9 tệp PNG (`Ctrl+S`), xuất báo cáo `.txt` UTF-8 và lưu log lịch sử tự động theo ngày tại `De13_BTL/logs/`.

---

## 3. Technology Stack

| Thành phần | Công nghệ / Thư viện | Phiên bản kiểm chứng (`.venv`) | Vai trò |
| :--- | :--- | :--- | :--- |
| Ngôn ngữ | Python | `3.12.9` | Runtime chính |
| Giao diện Desktop | PySide6 (Qt 6) | `6.12.0` | UI, custom canvas, bảng, dialog, `QThread` + Signal/Slot |
| Thuật toán & Ma trận | NumPy | `2.5.4` | Cài đặt 100% Histogram, Stretch, HE, CLAHE, Gamma, Otsu |
| Xử lý ảnh & Màu sắc | OpenCV (`opencv-python`) | `5.0.0.93` | Đọc/ghi ảnh, `BGR↔LAB`, `BGR↔GRAY`, `GaussianBlur`, `findContours` |
| Trực quan hóa đồ thị | Matplotlib (`backend_qtagg`) | `3.11.2` | Vẽ Histogram, đường cong $\sigma_B^2(t)$, biểu đồ thống kê Batch |
| Đọc ảnh đa định dạng | Pillow (`PIL`) | `13.0.0` | Tầng fallback GIF/ICO/TGA/PSD/EXIF (đã khai báo trong `requirements.txt`) |
| Kiểm thử tự động | `unittest` (Standard Library) | Built-in | Unit test, edge cases, regression & headless PySide6 GUI |

---

## 4. Architecture

```text
De13_BTL/
├── main.py                        # Ứng dụng chính (I/O, Algorithms, Metrics, QThread Workers, UI)
├── requirements.txt               # Thư viện phụ thuộc (đã bao gồm pillow & ghi chú pillow-heif)
├── README.md                      # Tổng quan dự án & hướng dẫn nhanh
├── docs/
│   ├── USER_GUIDE.md              # Hướng dẫn sử dụng từng bước cho người dùng cuối
│   ├── TROUBLESHOOTING.md         # Runbook xử lý sự cố chuẩn L1 / L2 / L3 & Health Check
│   ├── PROJECT_AUDIT.md           # Báo cáo kiểm định, Ma trận 40 Test Cases & Defect Lifecycle (RCA)
│   └── screenshots/               # Ảnh chụp thực tế giao diện ứng dụng
├── tests/
│   └── test_app.py                # 40 test cases tự động (Unit + Edge Cases + GUI + Async Workers)
├── assets/                        # Icon, ảnh mẫu và bộ dữ liệu thử nghiệm (1-30, dataset_100)
└── logs/                          # Nhật ký thao tác sinh ra theo ngày (history_YYYY-MM-DD.log)
```

**Luồng xử lý & Kiến trúc bất đồng bộ:**
```mermaid
flowchart LR
    A["Input Image / Folder"] --> B["read_image_universal()<br/>(OpenCV → Pillow → QImage<br/>Alpha-composite nền trắng)"]
    B --> C["Cache Gray + Hist + CIE LAB"]
    C --> D["Enhancement Engine<br/>(HE / Stretch / CLAHE / Gamma trên kênh L)"]
    D --> E["Metrics & Verdict<br/>(CII, AMBE, SSIM, PSNR, ΔQ)"]
    D --> F["Otsu Engine<br/>(T, Mask, σ²_B(t), IoU, Dice, DiffMap)"]
    A --> W["QThread Workers<br/>(BatchBenchmarkWorker / CompareMethodsWorker)"]
    W -->|Signal / Slot| G["Main UI Thread<br/>(Canvas, Plots, Tables, CSV/PNG/TXT, Daily Logs)"]
    E --> G
    F --> G
```

---

## 5. Algorithms

Toàn bộ thuật toán chính được tự cài đặt bằng **NumPy** trong [`main.py`](main.py):

1. **Tính Histogram 256 mức xám (`calculate_histogram`):** $h(r_k) = n_k$ tối ưu bằng `np.bincount(..., minlength=256)`.
2. **Kéo giãn tương phản tuyến tính (`contrast_stretch`):**
   $$s = \text{round}\!\left(\text{clip}\!\left(\frac{r - r_{\min}}{r_{\max} - r_{\min}} \cdot (s_{\max} - s_{\min}) + s_{\min},\; s_{\min},\; s_{\max}\right)\right)$$
   Dùng LUT 256 phần tử `float64`, validate tham số đầu vào và giữ nguyên ảnh khi $r_{\max} \le r_{\min}$.
3. **Cân bằng Histogram (`histogram_equalization`):** $s_k = \text{round}\!\left(\frac{\text{CDF}(k) - \text{CDF}_{\min}}{N - \text{CDF}_{\min}} \times 255\right)$.
4. **CLAHE (`clahe_enhance`):** Chia lưới cục bộ, cắt đỉnh vượt `clip_limit`, phân phối lại phần dư và nội suy song tuyến tính (bilinear).
5. **Biến đổi Gamma (`gamma_correction`):** $s = \text{round}\!\left(255 \cdot (r / 255)^\gamma\right)$.
6. **Bảo toàn màu sắc (`enhance_color_image`):** Tách `BGR → CIE LAB`, nâng cao duy nhất kênh độ sáng $L$, giữ nguyên kênh sắc độ $A, B$, ghép lại `LAB → BGR`.
7. **Phân đoạn ngưỡng Otsu (`otsu_threshold_full`):** Tối đa hóa $\sigma_B^2(t) = \frac{[\mu_T \cdot \omega_0(t) - \mu(t)]^2}{\omega_0(t)(1 - \omega_0(t))}$; ảnh rỗng báo `ValueError`, ảnh đồng nhất `min == max = c` trả `T = c`, `mask` toàn `0` và `variance` toàn `0.0`.
8. **Đánh giá định lượng (`compute_pair_quality_metrics`, `compute_mask_metrics`, `evaluate_enhancement_outcome`):** MSE, PSNR, SSIM, AMBE, CII, IoU, Dice và điểm tổng hợp $\Delta Q$.

---

## 6. Installation

Yêu cầu: **Python 3.10+** (đã kiểm chứng trên **Python 3.12.9** trên Windows).

```powershell
# 1. Di chuyển vào thư mục dự án
cd BTL_XLAVTG

# 2. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt toàn bộ thư viện bắt buộc (bao gồm numpy, opencv-python, PySide6, matplotlib, pillow)
pip install -r De13_BTL\requirements.txt

# 4. (Tùy chọn) Hỗ trợ ảnh Apple HEIC/HEIF
pip install pillow-heif
```

---

## 7. Usage & Support Operations

Khởi chạy ứng dụng:
```powershell
.\.venv\Scripts\python.exe De13_BTL\main.py
```

- **Hướng dẫn sử dụng từng bước:** [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)
- **Tài liệu xử lý sự cố (Runbook L1/L2/L3 & Escalation Matrix):** [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)
- **Báo cáo kiểm định, Test Matrix & Root Cause Analysis:** [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md)
- **Nhật ký vận hành hằng ngày:** tự động lưu tại `De13_BTL/logs/history_YYYY-MM-DD.log` (có thể xem và mở trực tiếp từ tab *Nhật ký xử lý*).

---

## 8. Testing & Health Check

Bộ kiểm thử tự động nằm tại [`tests/test_app.py`](tests/test_app.py) gồm **40 test cases** (đọc ảnh & 5 loại tệp lỗi, PNG RGBA alpha-composite, thuật toán & đối chiếu OpenCV, biên ảnh đen/trắng/128/rỗng/`1×1`/`2×2`, tích hợp GUI PySide6, `QThread` workers, hủy tác vụ, xử lý lỗi worker, xuất PNG/TXT/CSV).

Chạy kiểm thử sức khỏe nhanh (Headless):
```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s De13_BTL/tests -v
```

**Kết quả kiểm chứng thực tế:**
- **Automated `unittest` (`offscreen`):** **40/40 PASS**, `0 FAIL` (`16.695s`).
- **Kiểm chứng Real Windows GUI (`windows` platform):** chạy Batch `CLAHE` trên 30 ảnh (`assets/1-30`) hoàn tất `30/30` trong `3.08s`, bộ đo nhịp `QTimer(25ms)` trên Main UI Thread ghi nhận `96` nhịp (`max_ui_gap_ms = 49.0 ms` — giao diện không treo).

---

## 9. Screenshots

Các ảnh chụp thực tế từ ứng dụng với ảnh mẫu `assets/sample_test.png`:

### Giao diện chính & Biểu đồ Histogram (Trước / Sau Cân bằng Histogram)
![Giao diện chính và Biểu đồ Histogram](docs/screenshots/01_main_histogram.png)

### Tab Phân đoạn Otsu, Bản đồ sai khác & Đường cong phương sai $\sigma^2(t)$
![Phân đoạn Otsu và so sánh mặt nạ](docs/screenshots/02_otsu_segmentation.png)

### Tab Bảng so sánh chi tiết (Bảng 1 trọng tâm & Bảng 2 thông số đầy đủ)
![Bảng so sánh chi tiết các chỉ số định lượng](docs/screenshots/03_comparison_tables.png)

---

## 10. Known Limitations

Các lỗi ưu tiên mức **High** (`BUG-01`) và **Medium** (`BUG-02`, `BUG-03`, `BUG-04`, `BUG-07`) đã được xử lý và kiểm chứng PASS. Các giới hạn mức **Low** còn lại trong backlog (chi tiết tại [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md#32-các-hạng-mục-mức-low-còn-lại-trong-backlog-chưa-sửa)):

1. **Lưu ảnh ghi đè im lặng (`BUG-08`):** `save_results()` ghi 4–9 tệp tên cố định (`01_anh_goc.png`...) vào thư mục chọn mà chưa hỏi xác nhận ghi đè.
2. **Kết luận báo cáo `.txt` cố định (`BUG-09`):** Mục 3 trong `export_report()` hiện in nhận xét học thuật tĩnh thay vì sinh động theo phương pháp/kết luận $\Delta Q$.
3. **Chi tiết log lỗi & hỗ trợ macOS (`BUG-10`):** Một số ngoại lệ đọc ảnh/ghi log đang bắt thầm; nút *Mở thư mục Log* hỗ trợ Windows & Linux, chưa hỗ trợ `open` trên macOS.
4. **Một số chi tiết biên mức thấp (`BUG-05`, `BUG-06`):** `CII` của ảnh đồng nhất (`std == 0`) trả `0.0` thay vì `1.0`; `compute_mask_metrics()` chưa chặn mảng `0×0`.
5. **Kiến trúc đơn tệp (`BUG-11`):** Toàn bộ ứng dụng hiện nằm trong `main.py` (`~4.300` dòng), có thể tách module (`core/`, `workers/`, `ui/`) khi mở rộng tiếp.
