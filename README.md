# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

- **Mã học viên (`group_id`):** `2A202603229`
- **Họ và tên:** Phan Hải Đăng (Làm cá nhân / Solo)
- **Track:** `A` — Tìm thêm dữ liệu cho lỗi bỏ sót người nhỏ

## Bản đồ tệp đối chiếu Rubric (Slide 54)

| Tiêu chí Rubric | Điểm | Tệp / Mục minh chứng trong Repo |
| :--- | :---: | :--- |
| **1. Hiểu vấn đề & nghiên cứu** | 20 | `README.md` (mục Vấn đề và nghiên cứu + 5 paper arXiv) |
| **2. Dữ liệu & quyền sử dụng** | 20 | [data_manifest.csv](./data_manifest.csv) (16 cột kiểm quyền, `dev`/`pool`/`excluded`) |
| **3. PoC & đối chứng** | 25 | [submission.json](./submission.json), [src/run_pipeline.py](./src/run_pipeline.py), [notebooks/day16_trackA_colab.ipynb](./notebooks/day16_trackA_colab.ipynb), [requirements.txt](./requirements.txt) |
| **4. Kiểm chứng & phân tích lỗi** | 25 | [evidence/selected.csv](./evidence/selected.csv), `evidence/fig_01..03.png`, `README.md` (Đối chứng & Phân tích lỗi) |
| **5. Demo & đóng góp** | 10 | `README.md` (mục Demo và đóng góp), [src/validate_submission.py](./src/validate_submission.py) |
| **6. Thử thách bổ sung** | +15 | `evidence/ablation.csv` (so sánh tách thành phần: `CLIP-only` vs `LowConf-only` vs `Full`) |

---

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

- **Phạm vi & Định nghĩa lỗi mục tiêu:** Mô hình phát hiện đối tượng nhẹ `ssdlite320_mobilenet_v3_large` (Torchvision) thường bỏ sót lớp `person` ở xa hoặc có kích thước nhỏ (`chiều cao < 32 px` hoặc `diện tích < 1024 px²`) tại ngưỡng `conf >= 0.30` và `IoU >= 0.50`. Nguyên nhân kỹ thuật: đầu vào bị resize xuống `320x320` và stride lớn của feature map làm mất đặc trưng không gian của các đối tượng nhỏ.
- **Giả thuyết:** Khi mô phỏng kho ứng viên chưa gán nhãn, việc kết hợp lọc trùng (`ImageHash`), lọc ảnh quá mờ (`Laplacian variance`), điểm tương đồng ngữ cảnh cảnh rộng/người ở xa từ `CLIP ViT-B/32`, và tín hiệu bất định từ `SSDLite320` (`0.15 <= conf < 0.45`) sẽ chọn được tỷ lệ ảnh chứa lỗi người nhỏ cao hơn so với lấy mẫu ngẫu nhiên trên cùng ngân sách `K = 20`.
- **Tài liệu kỹ thuật tham khảo (đọc miễn phí trên arXiv):**
  1. **Liu et al. (2016)**, *SSD: Single Shot MultiBox Detector* — chỉ ra hạn chế của SSD với vật thể nhỏ do tầng nông thiếu ngữ cảnh và tầng sâu mất độ phân giải ([Abstract](https://arxiv.org/abs/1512.02325) | [PDF](https://arxiv.org/pdf/1512.02325.pdf)).
  2. **Fu et al. (2017)**, *DSSD: Deconvolutional Single Shot Detector* — phân tích nguyên nhân SSD yếu ở vật thể nhỏ và cách bổ sung kết nối top-down ([Abstract](https://arxiv.org/abs/1701.06659) | [PDF](https://arxiv.org/pdf/1701.06659.pdf)).
  3. **Howard et al. (2019)**, *Searching for MobileNetV3* — kiến trúc MobileNetV3 tích hợp vào đầu phát hiện **SSDLite** ([Abstract](https://arxiv.org/abs/1905.02244) | [PDF](https://arxiv.org/pdf/1905.02244.pdf)).
  4. **Radford et al. (2021)**, *Learning Transferable Visual Models From Natural Language Supervision (CLIP)* — cơ sở dùng zero-shot text-image cosine similarity truy vấn ảnh không cần nhãn ([Abstract](https://arxiv.org/abs/2103.00020) | [PDF](https://arxiv.org/pdf/2103.00020.pdf)).
  5. **Lin et al. (2014)**, *Microsoft COCO: Common Objects in Context* — nguồn dữ liệu và định nghĩa vật thể nhỏ `area < 32² = 1024 px²` ([Abstract](https://arxiv.org/abs/1405.0312) | [PDF](https://arxiv.org/pdf/1405.0312.pdf)).

### Dữ liệu và quyền sử dụng

- **Nguồn dữ liệu:** 100 ảnh trích ngẫu nhiên (`seed=16`) từ tập `COCO-2017 validation` thông qua `FiftyOne Dataset Zoo` (`include_id=True`, `include_license="url"`).
- **Cách chia tập:**
  - Các mẫu thiếu hoặc không rõ giấy phép được gán `rights_status=review`, `role=excluded`.
  - Các mẫu hợp lệ (`rights_status=allowed`) được chia thành `20` ảnh `dev` (kiểm tra ngưỡng/code) và `80` ảnh `pool` (kho ứng viên giả lập chưa gán nhãn).
  - Nhãn Ground Truth (GT) của tập `pool` được tách riêng khỏi pipeline xếp hạng và chỉ mở sau khi đã khóa danh sách `K = 20` ảnh của cả hai phương pháp.
- **Quyền sử dụng & Mô hình:**
  - Ảnh COCO sử dụng theo giấy phép Creative Commons gắn với từng mẫu (ghi chi tiết từng dòng trong `data_manifest.csv`). Chỉ các ảnh có `share_allowed=yes` (CC-BY / CC-BY-SA / Public Domain, không `-ND`) mới được dùng làm ảnh minh họa trong `evidence/`.
  - Mô hình dùng trọng số công khai: `torchvision` `SSDLite320_MobileNet_V3_Large_Weights.DEFAULT` và `open_clip` `ViT-B-32` (`laion2b_s34b_b79k`).

### Cài đặt và chạy lại

- **Cấu trúc thư mục:**
  - `submission.json`, `data_manifest.csv`, `evidence/selected.csv`, `evidence/fig_01..03.png`
  - `src/run_pipeline.py` (chạy toàn bộ pipeline), `src/validate_submission.py` (kiểm tra hợp lệ)
  - `notebooks/day16_trackA_colab.ipynb` (notebook chạy trên Google Colab)
- **Thư viện chính (`requirements.txt`):** `python >= 3.10`, `fiftyone`, `torch`, `torchvision`, `open-clip-torch`, `imagehash`, `opencv-python-headless`, `pillow`, `matplotlib`, `pandas`, `scikit-learn`.
- **Lệnh chạy lại:**
  ```bash
  pip install -r requirements.txt
  python src/run_pipeline.py --repo-dir . --checked-by "Phan Hải Đăng"
  python src/validate_submission.py .
  ```

### Đối chứng và kết quả

*(Sau khi chạy notebook Colab xong, mở `evidence/metrics_summary.json` và điền số liệu thật vào bảng dưới đây)*

- **Điều kiện so sánh:** Cùng kho ứng viên `pool` (80 ảnh COCO-2017 validation), cùng ngân sách `K = 20` ảnh, cùng quy tắc xác minh (`conf >= 0.30, IoU >= 0.50`, GT `person` có `h < 32 px` hoặc `area < 1024 px²`).
- **Đơn vị đếm:** Ảnh (`image`).

| Phương pháp | Số ảnh đạt lỗi mục tiêu (`hits / K`) | Tỷ lệ (`%`) | Ghi chú |
| :--- | :---: | :---: | :--- |
| `baseline` (Ngẫu nhiên, `seed=16`) | `<ĐIỀN>/20` | `<ĐIỀN>%` | Đối chứng |
| `proposed` (`ImageHash + Blur + CLIP + SSDLite`) | `<ĐIỀN>/20` | `<ĐIỀN>%` | Tất định (`seed=null`) |
| **Chênh lệch (Proposed - Baseline)** | — | **`<ĐIỀN> điểm phần trăm`** | — |

- **Bằng chứng chi tiết:** Xem [evidence/selected.csv](./evidence/selected.csv) và 3 ảnh minh họa (`share_allowed=yes`) tại `evidence/fig_01.png`, `evidence/fig_02.png`, `evidence/fig_03.png`.

### Phân tích lỗi và bước tiếp theo

- **Ca sai / Hạn chế của phương pháp:**
  - *Trường hợp thất bại (`evidence/fig_03.png`):* `CLIP` có thể chấm điểm cao cho các ảnh cảnh rộng ngoài trời (đường phố, công viên, bãi biển) không thực sự chứa người nhỏ bị sót, hoặc chỉ chứa các vật thể mảnh dễ gây nhầm (cột, biển báo, bóng người), dẫn đến chọn nhầm mẫu không có lỗi mục tiêu.
  - *Giới hạn:* Bài thí nghiệm mới chứng minh hiệu quả **chọn đúng ảnh có lỗi** từ kho chưa gán nhãn, **chưa** kết luận tăng recall của mô hình sau huấn luyện lại.
- **Bước tiếp theo:** Đưa tập `K = 20` ảnh đã chọn lên công cụ gán nhãn (CVAT) để hoàn thiện nhãn GT chính xác, sau đó kiểm chứng hiệu quả fine-tune hoặc áp dụng suy luận cắt lưới (SAHI) trên tập `test` độc lập.

### Demo và đóng góp

- **Đóng góp (Làm cá nhân — Solo):**
  - `2A202603229` — Phan Hải Đăng: tự thiết kế giả thuyết, chuẩn bị script & notebook Colab, kiểm tra giấy phép dữ liệu (`data_manifest.csv`), chạy đối chứng `baseline` vs `proposed`, xác minh kết quả (`evidence/selected.csv`) và phân tích lỗi.
- **Kịch bản demo:** Chạy `python src/validate_submission.py .`, mở `evidence/fig_01..03.png` giải thích 2 ca bắt trúng người nhỏ bị sót và 1 ca thất bại của `CLIP`.
- **Thử thách bổ sung (+15 điểm — Phân tích ảnh hưởng từng thành phần):** Xem bảng kết quả tách thành phần trong `evidence/ablation.csv` (so sánh `baseline_random`, `ablation_clip_only`, `ablation_lowconf_only`, và `proposed_full` trên cùng `K = 20`):

| Biến thể phương pháp | `hits / K` | Tỷ lệ (`%`) | Chênh vs Baseline (điểm %) |
| :--- | :---: | :---: | :---: |
| `baseline_random` | `<ĐIỀN>/20` | `<ĐIỀN>%` | `0.00` |
| `ablation_clip_only` | `<ĐIỀN>/20` | `<ĐIỀN>%` | `<ĐIỀN>` |
| `ablation_lowconf_only` | `<ĐIỀN>/20` | `<ĐIỀN>%` | `<ĐIỀN>` |
| `proposed_full` | `<ĐIỀN>/20` | `<ĐIỀN>%` | `<ĐIỀN>` |
