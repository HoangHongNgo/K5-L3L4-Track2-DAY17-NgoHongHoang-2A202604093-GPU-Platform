# Phân loại ảnh kiện hàng của LogiX-VN ở quy mô 100×

Dùng lại đúng model ResNet-18 ở Section 1. Số có nguồn: **[S1]** = `results/s1.json`, **[S2]** = `results/s2.json` / `submission/s2/FINDINGS.md`, **[giả định]** = tôi tự đặt và nêu lý do. Phần số máy đọc nằm ở `design.yaml`.

## 1. Ứng dụng và tải

Camera ở trạm phân loại chụp mỗi kiện, gửi ảnh crop 32×32 (resize lên 64×64), model trả về lớp để bộ chuyển hướng đưa kiện vào đúng máng. Đường đi của một request: **camera → gateway → preprocess (giải mã, crop, uint8) → classifier GPU (batch) → kết quả về bộ chuyển hướng**.

- **[giả định]** hiện 1 trạm ≈ 20 img/s; 100× → **λ peak = 8 000 img/s**, trung bình ngày = peak/4 = 2 000 img/s (phân loại theo đợt, cao điểm buổi tối). SLO **p95 ≤ 200 ms** vì kiện chạy băng chuyền đến bộ chuyển hướng trong chưa đầy một giây.
- Nếu giả định sai (peak 16 000): classifier cần ⌈16000/2866⌉ = 6 replica thay vì 3; gateway 18, preprocess 26. Vì vậy `maxReplicaCount: 6` cho tầng GPU để có chỗ cho kịch bản này.

## 2. Nút thắt

- **Classifier là GPU-bound.** [S1] ở batch 16 baseline chỉ 1 402 img/s vì kernel nhỏ; sau khi tăng batch lên 64 và preprocess trên GPU đạt **X = 4 777 img/s**, p95 12.6 ms. Con số này là nền cho sizing.
- **Preprocess là CPU-bound, ngay cả khi viết Python thuần.** [S2] đường scaling W1 cho thấy 4 process chỉ đạt **2.24×** (hiệu suất 56%, Amdahl **s ≈ 0.24**) và 8 process còn tệ hơn (1.86×). Do đó mỗi pod 4 vCPU với 4 process ≈ 400 × 2.24 ≈ 890 img/s; tôi scale **ra nhiều pod nhỏ** thay vì 1 pod nhiều process.
- **Gateway là IO-bound.** [S2] matrix: threads/async đạt 6.6–7.9× trên workload chờ IO (W3), nên một pod async xử lý được nhiều kết nối; chỉ cần ít CPU.
- **Tín hiệu scale không phải CPU.** [S2] trên cùng trace: policy CPU p95 chờ **171 s**, policy theo hàng đợi **1 s** vì worker IO/GPU chỉ ~15% CPU khi bận hết. Hai tầng sau gateway scale theo queue depth; gateway theo số kết nối đồng thời.

## 3. Sizing

`replicas = ⌈λ·share / (X·ρ)⌉`, λ = 8 000:

| tầng | X (img/s/replica) | ρ | replicas peak | W (s) | L = λW | cold start |
|---|---:|---:|---:|---:|---:|---:|
| gateway | 1 500 (giả định) | 0.6 | ⌈8.89⌉ = **9** | 0.010 | 80 | 5 s |
| preprocess | 890 (từ S2 + giả định 400/core) | 0.7 | ⌈12.84⌉ = **13** | 0.030 | 240 | 8 s |
| classifier | **4 777 [S1]** | 0.6 | ⌈2.79⌉ = **3** | 0.035 | 280 | 30 s |

- Headroom khi khởi động: **λ·T_cold** = 8 000 × 30 s = 240 000 ảnh có thể tích lại trong lúc pod GPU mới chưa Ready. [S1] đo `T_cold = 0.17 s` (load weights + batch đầu), nhưng một pod thật còn phải kéo image và init CUDA, nên tôi đặt 30 s **[giả định]**. Vì thế không được đợi đến khi tải đã tới mới scale: tầng GPU giữ thêm ~50% headroom (ρ = 0.6) và được scale trước các đợt (lịch) cộng với queue depth.
- Không có LLM nên không cần tính KV cache; VRAM của ResNet-18 ở batch 64 nhỏ (< 1 GB), một T4 16 GB dư.

## 4. Kiến trúc

```
camera ─► gateway (Deployment, async)
             │ concurrency
             ▼
         queue (Redis stream) ─► preprocess (Deployment, 4 vCPU) ─► queue ─► classifier (GPU, batch ≤64, wait ≤20 ms)
                                      ▲ scale: queue depth (KEDA)              ▲ scale: queue depth (KEDA) + lịch
                                                                               └─► kết quả → bộ chuyển hướng
```

Mỗi tầng là Deployment (classifier là InferenceService trong `design.yaml`; manifest dùng Deployment để chạy với cluster thuần). **Queue ở giữa** cho phép hấp thụ đợt tăng đột biến trong lúc pod mới khởi động và tách tốc độ scale từng tầng. Không dùng CPU làm tín hiệu vì [S2]: CPU không thấy hàng đợi của worker IO/GPU.

## 5. GPU

- **NVIDIA T4 16 GB × 1 mỗi replica, 3 replica ở peak**, `dedicated` (không chia). ResNet-18 ở batch 64 đã dùng hết đáng kể một GPU nhỏ (X = 4 777 img/s đo được), p95 12.6 ms; time-slicing hay MPS làm p95 khó đoán và không cần vì model nhỏ; MIG chỉ có trên A100/H100 (đắt, thừa). Tôi chọn T4 vì rẻ và đủ; số X đo trên GTX 1650 là cận dưới bảo thủ (T4 mạnh hơn).
- Nhiều team: nếu chung cluster, dùng Kueue với quota GPU riêng cho team phân loại (ví dụ 4 GPU), phần dư cho team khác mượn được.

## 6. Manifest (`manifests/`)

- `classifier.yaml`: Deployment (1 GPU nguyên, `startupProbe` + `readinessProbe` chỉ OK khi model đã load và warm-up), Service, PodDisruptionBudget.
- `classifier-autoscaler.yaml`: KEDA `ScaledObject` theo `classifier_queue_depth`, ngưỡng 2 866 (= X·ρ).
- `preprocess.yaml`: Deployment 4 vCPU, 4 process.

## 7. Khi nó hỏng (riêng cho ứng dụng này)

1. **Đợt cao điểm nhanh hơn thời gian khởi động pod GPU.** Phát hiện: tuổi hàng đợi p95 > 1 s. Phản ứng: scale theo queue (tính cả pod đang starting, như `policy_queue` ở S2), scale theo lịch trước đợt, và nếu hàng đợi vượt SLO thì cho kiện đi máng thủ công thay vì chờ.
2. **Pod Running nhưng model chưa load / OOM ở batch 64.** Phát hiện: readiness fail, GPU memory > 90%. Phản ứng: probe chỉ qua khi đã warm-up; giảm `MAX_BATCH` xuống 32 rồi restart.
3. **Bao bì/camera mới làm model sai nhưng tự tin (drift).** Phát hiện: tỷ lệ dự đoán có max-softmax < 0.5 tăng gấp đôi trong 10 phút, hoặc scanner báo sai máng. Phản ứng: đẩy kiện độ tin cậy thấp sang máng thủ công, báo ML owner, rollback phiên bản model.
4. **Node GPU spot bị thu hồi giữa đợt.** Phát hiện: sự kiện terminate, replicas ready < cần. Phản ứng: giữ 1 GPU on-demand làm nền, PDB, queue giữ việc trong lúc pod thay thế khởi động.

## 8. Chi phí và phương án rẻ hơn

Giá **[giả định]** T4 on-demand ≈ 0.50 USD/GPU-giờ.

- GPU-giờ/ngày: tối thiểu **24** (1 GPU luôn bật); peak ngày điển hình **36** (3 GPU trong ~6 giờ cao điểm, +12).
- Chi phí GPU/ngày ≈ 36 × 0.50 = **18 USD**; CPU của gateway + preprocess ≈ 31 USD/ngày [giả định giá vCPU]. Tổng ≈ 49 USD/ngày cho 2 000 img/s × 86 400 s = 172.8 triệu ảnh → ≈ **0.00028 USD / 1 000 request**.
- **Rẻ hơn:** chạy các GPU bậc thang trên **spot** (rẻ ~65–70%, GPU còn ≈ 5–6 USD/ngày), giữ 1 GPU on-demand. Giá phải trả: bị thu hồi (failure mode 4), p95 xấu hơn ngắn hạn. Điểm hòa vốn: spot chỉ đáng khi hàng đợi + máng thủ công hấp thụ được khoảng trống một cú thu hồi (khoảng 30 s cold start × λ). Phương án thứ hai: nâng ρ từ 0.6 lên 0.8 vẫn cần ⌈8000/(4777·0.8)⌉ = 3 GPU ở peak, nên không tiết kiệm được gì ở peak (chỉ lợi ở mức trung bình) mà làm mất headroom cho cold start; tôi không chọn.
