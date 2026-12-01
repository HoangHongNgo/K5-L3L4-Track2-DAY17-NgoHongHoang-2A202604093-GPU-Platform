# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Ngô Hồng Hoàng
- MSSV: 2A202604093
- Lớp: L3-Track2
- Link repo bài nộp: https://github.com/HoangHongNgo/K5-L3L4-Track2-DAY17-NgoHongHoang-2A202604093-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường: S1 và S2 đều chạy trên một laptop Windows 11 (12 logical core, Python 3.13.17) có GPU **NVIDIA GeForce GTX 1650 4 GiB**, driver 581.57, PyTorch 2.14.1+cu126.
- Nguồn S1: **số đo GPU thật của máy này**, không dùng fixture (`results/env.json`, `valid: true`).

## 2. Tóm tắt cách làm

S1: profile baseline (chờ dữ liệu 6.5 ms vs move+compute 26.2 ms), rồi 4 lượt tối ưu cộng dồn (`bs64`, `no_item`, `gpu_preproc`, `infer_bs64`) và 2 lượt thử không giúp (`amp`, `infer_fp16`); mỗi lượt có một commit. S2: viết dự đoán và commit trước, rồi sửa spawn/executors/shard, viết `policy_queue`, chạy matrix, scaling, shard, hai policy. S3: thiết kế dịch vụ phân loại ảnh kiện hàng 100× với 3 tầng, dùng số từ S1/S2.

Checkpoint: CP1–CP5 đều có sản phẩm; chưa làm phần thử thách/bonus (YOLOX, gloo, Ray). Giới hạn: ngưỡng speed-up GPU của lớp chưa hiệu chuẩn; T_cold đo được chỉ 0.17 s nên không phản ánh cold start của pod thật.

## 3. Kết quả và bằng chứng

### S1 — GPU
[STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · [s1.json](../../results/s1.json). Baseline: train 509 img/s, infer 1402 img/s. Lượt export `infer_bs64`: train 1402 img/s (2.75×), infer **4777 img/s (3.41×)**, p95 12.62 ms, T_cold 0.170 s. Raw: `results/s1/bench_*.json`, `results/s1/profile_baseline_summary.json`. Thay đổi không giúp: `amp` (train 424 img/s, 0.30× so với lượt trước) và `infer_fp16` (infer 1325 img/s, p95 47.6 ms), giải thích trong OPTIMISE.

### S2 — Cụm worker
[predictions.yaml](../../submission/s2/predictions.yaml) (commit `f822cae`, trước matrix) · [FINDINGS.md](../../submission/s2/FINDINGS.md) · [s2.json](../../results/s2.json). Matrix 12/12 ô; `s2 spawn` chạy được; shard 6000/6000 đúng một lần, imbalance 1.03×; Amdahl s ≈ 0.24; policy queue p95 chờ 1 s so với CPU 171 s.

### S3 — Thiết kế scale
[design.yaml](../../submission/s3/design.yaml) · [DESIGN.md](../../submission/s3/DESIGN.md) · manifests: [classifier.yaml](../../submission/s3/manifests/classifier.yaml), [classifier-autoscaler.yaml](../../submission/s3/manifests/classifier-autoscaler.yaml), [preprocess.yaml](../../submission/s3/manifests/preprocess.yaml). Tám câu hỏi tương ứng mục 1–8 của DESIGN.md. `s3 check`: 22/22.

## 4. Quyết định kỹ thuật

- Chọn `BATCH_SIZE` 64: profile cho thấy 80% thời gian ở move+compute với kernel nhỏ; đổi batch cho train 509 → 1039 img/s.
- Con số bảo vệ được: **X = 4777 img/s**, lấy từ `bench_infer_bs64.json` (img/s end-to-end của một epoch inference 10k ảnh ở batch 64 trên GTX 1650); đổi batch hoặc GPU thì X đổi và `replicas = ⌈λ/(X·ρ)⌉` ở S3 đổi theo (ví dụ ρ 0.6 → 0.8 vẫn 3 GPU ở λ = 8000).
- `policy_queue` ước lượng tốc độ đến từ hàng đợi và đếm cả worker đang khởi động; scale-down chậm 1 worker mỗi lần sau 10 s nhu cầu thấp.

## 5. Khó khăn và cách xử lý

- `demo_spawn.py` chạy lại code ở module level trong process con dưới spawn → bọc vào `if __name__ == "__main__"`.
- `lambda` không pickle được dưới spawn → dùng hàm module-level `_star`.
- Lượt `bs64` làm infer chậm đi (1154 vs 1402) vì lúc đó `INFER_BATCH` còn 16 và có nhiễu; chỉ sửa đúng một thứ mỗi lượt giúp tách được tác động.
- Phát hiện kết quả S1 cũ chưa commit theo từng tag nên tôi chạy lại toàn bộ chuỗi, mỗi tag một commit.

## 6. Tự đánh giá

`python run.py grade` (ước tính phần script, GPU chưa hiệu chuẩn): xem lệnh để lấy số hiện hành; TA chưa chấm. Mục chưa làm: bonus. Tôi chưa push repo và chưa nộp LMS.

**Công cụ AI:** Claude (Claude Code) hỗ trợ viết/sửa code `lab/`, chạy các lệnh đo, viết `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md` và bản nháp báo cáo này, theo phiên bản `RULES.md` trong repo của tôi cho phép dùng AI. Số đo do các lệnh của lab sinh ra, không sửa tay. Tôi phải tự đọc lại và giải thích được từng con số trước khi nộp.

## 7. Tài liệu tham khảo

Chỉ dùng tài liệu trong repo đề bài (`docs/`) và tài liệu PyTorch/Kubernetes/KEDA phổ biến; không sao chép code ngoài.
