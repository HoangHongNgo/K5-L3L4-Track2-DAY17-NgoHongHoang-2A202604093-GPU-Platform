# OPTIMISE · Section 1

Máy: GTX 1650 4 GiB (xem [STACK.md](STACK.md)). Mọi số lấy từ `results/s1/bench_<tag>.json` do `python run.py s1 bench --tag <tag>` sinh ra; mỗi tag có một commit `S1: <tag>` chứa đúng code của lượt đo đó. Đơn vị: train = ảnh/giây của một epoch 10k ảnh; infer = ảnh/giây end-to-end; p95 = ms mỗi batch. Seed cố định nên agreement so với fp32 tham chiếu luôn ≥ 0.995 (ngưỡng 0.98).

## Chẩn đoán trước khi sửa (profile baseline)

`python run.py s1 profile --tag baseline` (`results/s1/profile_baseline_summary.json`): mỗi bước chờ dữ liệu **6.5 ms**, move+compute **26.2 ms** (≈ 20% / 80%). Baseline: train **509 img/s** (epoch 19.6 s), infer **1402 img/s**, p95 8.45 ms, cold start 0.22 s.

Đọc profile + code baseline, tôi gọi tên ba nút thắt theo thứ tự lớn → nhỏ:

1. **Compute chưa hiệu quả vì batch quá nhỏ (16).** 626 bước/epoch, mỗi bước phát hàng trăm kernel nhỏ của ResNet-18: GPU bị chặn bởi chi phí launch/Python chứ không phải FLOPs.
2. **CPU↔GPU đồng bộ mỗi bước:** `loss.item()` buộc CPU chờ GPU sau mỗi bước nên không thể xếp hàng bước tiếp theo.
3. **Chuẩn bị ảnh trên CPU từng ảnh một:** `Dataset.__getitem__` dùng PIL resize + ToTensor + Normalize, gửi float32 qua PCIe (lớn gấp 4 lần uint8); đây là phần 6.5 ms "chờ dữ liệu".
4. Inference batch 16 cũng bị nút thắt kiểu (1) và (3).

## Các lượt (mỗi lượt đổi đúng một thứ, cộng dồn)

| tag | nút thắt tôi thấy | đổi gì | train img/s | infer img/s | infer p95 ms |
|---|---|---|---:|---:|---:|
| baseline | | code gốc | 509 | 1402 | 8.45 |
| `bs64` | GPU launch-bound ở batch 16 | `BATCH_SIZE` 16 → 64 | **1039** (2.04×) | 1154 | 12.15 |
| `no_item` | `.item()` sync mỗi bước | giữ loss trên GPU (`loss.detach()`), `torch.stack().tolist()` ở cuối | **1377** (+33% so với bs64) | 1155 | 11.77 |
| `gpu_preproc` | chuẩn bị ảnh per-sample trên CPU, float32 qua PCIe | `BatchLoader` cắt batch uint8 từ tensor; resize + normalise bằng `F.interpolate` trên GPU | 1431 (+4%) | **1943** | 9.89 |
| `infer_bs64` | inference batch nhỏ | `INFER_BATCH` 16 → 64 | 1402 | **4777** (3.41× baseline) | 12.62 |
| `amp` | (thử) fp32 chậm? | autocast fp16 + GradScaler trong train | 424 (**0.83×**) | 4724 | 13.07 |
| `infer_fp16` | (thử) fp32 chậm? | `model.half()` + input half | 1408 | 1325 (**0.95×**) | **47.55** |

Lượt tốt nhất được export: **`infer_bs64`** → `results/s1.json`: X = 4777 img/s, p95 = 12.62 ms ở batch 64, T_cold = 0.170 s. Speed-up train 2.76× (1402/509; chọn từ `bench_infer_bs64.json`: 1402 img/s), infer 3.41×; loss tail không tệ hơn (1.65 vs 1.86 baseline). Code cuối cùng trong `lab/s1/pipeline.py` đúng là code của tag `infer_bs64` (commit "back to infer_bs64 code").

## Giải thích từng bước

- **bs64** giúp train 2×: cùng số kernel nhưng mỗi kernel làm gấp 4 lần việc, GPU hết đói. Infer giảm nhẹ (1154 so với 1402 ở bước này) vì lúc đó `INFER_BATCH` vẫn 16 và dao động do nhiệt/boost clock của GPU laptop; bước infer chỉ cải thiện khi chính nó được sửa (`infer_bs64`). Đó là lý do mỗi lượt chỉ đổi một thứ và đọc cột tương ứng.
- **no_item** gỡ điểm sync, +33% train. Nó chỉ lộ ra sau khi batch đã lớn, vì ở batch 16 GPU vẫn là bên chậm.
- **gpu_preproc** chỉ +4% train: chờ dữ liệu 6.5 ms của baseline đã biến mất, nhưng ở batch 64 compute (≈ 45 ms/bước) lớn hơn nhiều, nên bước này nhỏ so với bs64. Với infer nó có tác động rõ (1155 → 1943) vì inference không có backward để che.
- **infer_bs64**: tăng batch suy luận làm infer ×2.5 (1943 → 4777) nhưng p95 từ 9.9 → 12.6 ms: throughput lên thì latency mỗi batch cũng lên. Với SLO 200 ms ở S3 vẫn dư.

## Hai thay đổi KHÔNG giúp ích (và vì sao)

1. **`amp` (autocast fp16 + GradScaler) làm train chậm đi: 1402 → 424 img/s (0.30×) khi đặt trên code `infer_bs64`; so với baseline là 0.83×.** GTX 1650 (TU117) không có tensor core fp16 hữu dụng như T4: fp16 không nhanh hơn fp32 đáng kể, trong khi autocast thêm các phép cast fp32↔fp16 và GradScaler (kiểm tra inf/NaN, `.item()`-kiểu sync). Mô hình nhỏ + ảnh 64×64 làm overhead cast lớn hơn lợi ích. (Đây là giải thích theo kiến trúc phần cứng; tôi chưa profile riêng kernel fp16.) Bài học: fp16 chỉ có lợi khi phần cứng có tensor core và phép tính đủ lớn.
2. **`infer_fp16` (`model.half()`): infer 4777 → 1325 img/s, p95 12.6 → 47.6 ms (0.95× baseline).** Nguyên nhân có khả năng nhất, cũng chưa kiểm bằng profile riêng: các kernel fp16 conv/BN của cuDNN trên Turing GTX 1650 chọn thuật toán chậm; ngoài ra preprocess phải `.half()` mỗi batch. Tôi giữ agreement 0.9955 (không sai kết quả) nhưng tốc độ tệ hơn nên loại.

Cả hai commit ("amp experiment", "infer_fp16 experiment") được giữ trong lịch sử, rồi code được trả về `infer_bs64`.

## Cold start (đầu vào cho S2 và S3)

`T_cold` = load state_dict + `eval()` + batch đầu tiên = **0.170 s** (`results/s1.json`). Rất nhỏ vì không `torch.compile` và model nhỏ; trong thực tế còn phải cộng thời gian kéo image, khởi động process CUDA (thường vài giây đến chục giây), nên ở S3 tôi dùng readiness probe và headroom lớn hơn con số đo này.

## Câu hỏi tự kiểm

- *Chỉ sửa được một thứ?* Tăng batch (bs64): +104% train, rẻ nhất, nhờ profile cho thấy 80% thời gian ở move+compute với kernel nhỏ.
- *Throughput lên thì p95?* Tăng (8.45 → 12.62 ms từ batch 16 lên 64). Ở S3 với SLO 200 ms tôi chọn batch 64.
