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

- **Phạm vi & Định nghĩa lỗi mục tiêu:** Mô hình phát hiện đối tượng nhẹ **Ultralytics `YOLO26n` (`yolo26n.pt`)** vẫn có thể bỏ sót lớp `person` ở xa hoặc có kích thước nhỏ (`chiều cao < 32 px` hoặc `diện tích < 1024 px²`) tại ngưỡng `conf >= 0.30` và `IoU >= 0.50` trong các cảnh đông người hoặc bị mờ/che khuất.
- **Giả thuyết:** Khi mô phỏng kho ứng viên chưa gán nhãn (`pool = 800`), việc thử nghiệm 5 phương pháp tìm kiếm (`m1_clip_zeroshot`, `m2_yolo_lowconf`, `m3_tiling_disagreement`, `m4_dev_knn_clip`, `m5_ensemble`) trên tập `dev` (`200` ảnh), tự động chọn mô hình ổn định nhất rồi áp dụng khóa danh sách `K = 100` trên `pool` sẽ đạt tỷ lệ trúng lỗi cao hơn lấy mẫu ngẫu nhiên (`seed=16`), đồng thời đảm bảo không rò rỉ nhãn `pool`.
- **Tài liệu kỹ thuật tham khảo (đọc miễn phí trên arXiv):**
  1. **Liu et al. (2016)**, *SSD: Single Shot MultiBox Detector* — chỉ ra hạn chế của SSD với vật thể nhỏ do tầng nông thiếu ngữ cảnh và tầng sâu mất độ phân giải ([Abstract](https://arxiv.org/abs/1512.02325) | [PDF](https://arxiv.org/pdf/1512.02325.pdf)).
  2. **Fu et al. (2017)**, *DSSD: Deconvolutional Single Shot Detector* — phân tích nguyên nhân SSD yếu ở vật thể nhỏ và cách bổ sung kết nối top-down ([Abstract](https://arxiv.org/abs/1701.06659) | [PDF](https://arxiv.org/pdf/1701.06659.pdf)).
  3. **Howard et al. (2019)**, *Searching for MobileNetV3* — kiến trúc MobileNetV3 tích hợp vào đầu phát hiện **SSDLite** ([Abstract](https://arxiv.org/abs/1905.02244) | [PDF](https://arxiv.org/pdf/1905.02244.pdf)).
  4. **Radford et al. (2021)**, *Learning Transferable Visual Models From Natural Language Supervision (CLIP)* — cơ sở dùng zero-shot text-image cosine similarity truy vấn ảnh không cần nhãn ([Abstract](https://arxiv.org/abs/2103.00020) | [PDF](https://arxiv.org/pdf/2103.00020.pdf)).
  5. **Lin et al. (2014)**, *Microsoft COCO: Common Objects in Context* — nguồn dữ liệu và định nghĩa vật thể nhỏ `area < 32² = 1024 px²` ([Abstract](https://arxiv.org/abs/1405.0312) | [PDF](https://arxiv.org/pdf/1405.0312.pdf)).

### Dữ liệu và quyền sử dụng

- **Nguồn dữ liệu:** 100 ảnh trích ngẫu nhiên (`seed=16`) từ tập `COCO-2017 validation` thông qua `FiftyOne Dataset Zoo` (`include_id=True`, `include_license="url"`).
- **Cách chia tập:**
  - Các mẫu thiếu hoặc không rõ giấy phép được gán `rights_status=review`, `role=excluded` (`1` ảnh trong tổng `1,000` ảnh COCO).
  - Các mẫu hợp lệ (`rights_status=allowed`, `999` ảnh) được chia thành `200` ảnh `dev` (dùng đánh giá và tự động chọn mô hình tốt nhất trong 5 phương án) và `799` ảnh `pool` (kho ứng viên giả lập chưa gán nhãn).
  - Nhãn Ground Truth (GT) của tập `pool` được tách riêng khỏi pipeline xếp hạng và chỉ mở sau khi đã khóa danh sách `K = 100` ảnh của cả hai phương pháp.
- **Quyền sử dụng & Mô hình:**
  - Ảnh COCO sử dụng theo giấy phép Creative Commons gắn với từng mẫu (ghi chi tiết từng dòng trong `data_manifest.csv`). Chỉ các ảnh có `share_allowed=yes` (CC-BY / CC-BY-SA / Public Domain, không `-ND`) mới được dùng làm ảnh minh họa trong `evidence/`.
  - Mô hình dùng trọng số công khai: `torchvision` `SSDLite320_MobileNet_V3_Large_Weights.DEFAULT` và `open_clip` `ViT-B-32` (`laion2b_s34b_b79k`).
- **Tính ngẫu nhiên, chống trùng lặp & chống rò rỉ dữ liệu (Zero Leakage):**
  - *Tính ngẫu nhiên & tái lập:* Tải mẫu COCO với `shuffle=True, seed=16`; `baseline` dùng `random.Random(16).sample()` trên `pool_ids` đã `sorted()`, còn `proposed` chạy tất định (`seed=null`, tie-break theo `sample_id`).
  - *Chống trùng lặp (`ImageHash`):* Hàm `select_top_k_dedup()` dùng perceptual hash (`imagehash.phash`), bỏ qua ảnh có khoảng cách Hamming `<= 5` so với các ảnh đã chọn để tránh trùng cảnh và tăng độ phủ.
  - *Chặn Data Leak & Toàn vẹn dữ liệu (`SHA-256`):* Nhãn GT của `pool` tách riêng vào `pool_gt_hidden` và chỉ mở sau khi khóa danh sách `K = 100`; việc tự động chọn mô hình thực hiện hoàn toàn trên `dev` (`200` ảnh). Đồng thời mỗi ảnh được băm `SHA-256` (12 ký tự đầu trong cột `checksum` của `data_manifest.csv`) để khóa toàn vẹn tệp ảnh và kiểm tra trùng mức byte giữa các tập.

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

- **Điều kiện so sánh:** Cùng kho ứng viên `pool` (`799` ảnh COCO-2017 validation hợp lệ), cùng ngân sách `K = 100` ảnh, cùng quy tắc xác minh tự động bằng nhãn GT (`YOLO26n`, `conf >= 0.30, IoU >= 0.50`, GT `person` có `h < 32 px` hoặc `area < 1024 px²`).
- **Đơn vị đếm:** Ảnh (`image`).

| Phương pháp | Số ảnh đạt lỗi mục tiêu (`hits / K`) | Tỷ lệ (`%`) | Ghi chú |
| :--- | :---: | :---: | :--- |
| `baseline` (Ngẫu nhiên, `seed=16`) | `12/100` | `12.0%` | Đối chứng |
| `proposed` (Tự động chọn trên `dev`: `m2_yolo_lowconf`) | `55/100` | `55.0%` | Tất định (`seed=null`) |
| **Chênh lệch (Proposed - Baseline)** | — | **`+43.0 điểm phần trăm`** | — |

- **Bằng chứng chi tiết:** Xem [evidence/selected.csv](./evidence/selected.csv), [evidence/dev_benchmark.csv](./evidence/dev_benchmark.csv), [evidence/metrics_summary.json](./evidence/metrics_summary.json), [evidence/confusion_matrix.csv](./evidence/confusion_matrix.csv), [evidence/confusion_matrices.png](./evidence/confusion_matrices.png), và 3 ảnh minh họa (`share_allowed=yes`) tại [evidence/fig_01.png](./evidence/fig_01.png), [evidence/fig_02.png](./evidence/fig_02.png), [evidence/fig_03.png](./evidence/fig_03.png).

- **Đánh giá Confusion Matrix 2×2 trên toàn kho `pool` (`N = 799`, `K = 100`, tổng số ảnh có lỗi thật = `114`):**
  - Coi mỗi phương pháp chọn là bộ phân loại nhị phân (`Selected = 1` cho 100 ảnh chọn, `Selected = 0` cho 699 ảnh còn lại) so với trạng thái lỗi thật (`Has Error = 1/0`).
  - `baseline_random`: `TP=12, FP=88, FN=102, TN=597` | `Prec@100=12.0%`, `Rec@100=10.53%`, `F1=11.22%`, `Spec=87.15%`.
  - `proposed (m2_yolo_lowconf)`: `TP=55, FP=45, FN=59, TN=640` | `Prec@100=55.0%`, `Rec@100=48.25%`, `F1=51.40%`, `Spec=93.43%`.
  - Chi tiết đầy đủ cả 6 phương án lưu tại [evidence/confusion_matrix.csv](./evidence/confusion_matrix.csv) và biểu đồ [evidence/confusion_matrices.png](./evidence/confusion_matrices.png).

### Phân tích lỗi và bước tiếp theo

- **Ca sai / Hạn chế của phương pháp:**
  - *Trường hợp thất bại ([evidence/fig_03.png](./evidence/fig_03.png)):* `m2_yolo_lowconf` có thể chọn nhầm ảnh có người tin cậy thấp (`0.15 <= conf < 0.45`) nhưng kích thước người thực tế lớn (`>= 32 px`, bị che khuất) hoặc vật thể gây nhầm, dẫn tới `FP=45/100`.
  - *So sánh từ Ablation (`dev` vs `pool`):* Trên tập `dev` (`K=25`), 4 phương pháp `m2`, `m3`, `m4`, `m5` hòa nhau `13/25 (52.0%)`, nên cơ chế chọn tự động lấy `m2_yolo_lowconf`. Khi mở nhãn `pool` (`K=100`), `m3_tiling_disagreement` đạt cao nhất **`62/100 (62.0%, +50.0 điểm %)`** và `m5_ensemble` đạt **`61/100 (61.0%)`**, trong khi `m4_dev_knn_clip` chỉ đạt `23/100 (23.0%)` do vector trung bình `CLIP` bị loãng ngữ cảnh.
  - *Giới hạn:* Bài thí nghiệm mới chứng minh hiệu quả **chọn đúng ảnh có lỗi** từ kho chưa gán nhãn, **chưa** kết luận tăng recall của mô hình sau huấn luyện lại.
- **Bước tiếp theo:** Dùng `m3_tiling_disagreement` / `m5_ensemble` làm bộ lọc chính, đưa tập `K = 100` ảnh đã chọn lên công cụ gán nhãn (CVAT) để hoàn thiện nhãn GT, sau đó kiểm chứng fine-tune `YOLO26n` hoặc áp dụng suy luận cắt lưới (SAHI) trên tập `test` độc lập.

### Demo và đóng góp

- **Đóng góp (Làm cá nhân — Solo):**
  - `2A202603229` — Phan Hải Đăng: tự thiết kế giả thuyết, cài đặt 5 chiến lược tìm kiếm (`CLIP`, `YOLO low-conf`, `2x2 Tiling`, `Dev-kNN`, `Ensemble`), tự động chọn mô hình tốt nhất trên `dev`, chạy đối chứng trên `pool`, lập Confusion Matrix 2×2 và phân tích lỗi.
- **Kịch bản demo:** Chạy `python src/validate_submission.py .`, mở `evidence/confusion_matrices.png` và `evidence/fig_01..03.png` giải thích các ca bắt trúng người nhỏ bị sót và 1 ca hạn chế.
- **Thử thách bổ sung (+15 điểm — So sánh 5 mô hình tìm kiếm & Tự động chọn trên `dev`):** Xem bảng kết quả đầy đủ trong [evidence/ablation.csv](./evidence/ablation.csv) và [evidence/dev_benchmark.csv](./evidence/dev_benchmark.csv):

| Biến thể phương pháp | `hits / K` | Precision@100 | Recall@100 | F1@100 | Chênh vs Baseline (điểm %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_random` | `12/100` | `12.0%` | `10.53%` | `11.22%` | `0.0` |
| `m1_clip_zeroshot` | `45/100` | `45.0%` | `39.47%` | `42.05%` | `+33.0` |
| `m2_yolo_lowconf` *(Auto-selected)* | `55/100` | `55.0%` | `48.25%` | `51.40%` | `+43.0` |
| `m3_tiling_disagreement` | **`62/100`** | **`62.0%`** | **`54.39%`** | **`57.95%`** | **`+50.0`** |
| `m4_dev_knn_clip` | `23/100` | `23.0%` | `20.18%` | `21.50%` | `+11.0` |
| `m5_ensemble` | `61/100` | `61.0%` | `53.51%` | `57.01%` | `+49.0` |
