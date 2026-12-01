# FINDINGS · Section 2

Máy: Windows 11, 12 logical core, Python 3.13.17, `spawn` bắt buộc. `n_workers = 8` (gợi ý của `check local`). Dự đoán lưu ở commit `f822cae` ("S2: predictions") **trước** khi chạy `s2 matrix`; file không được sửa sau đó. Số đo: `results/s2/*.json`, tổng hợp `results/s2.json`.

Ghi chú trung thực: một lần chạy `scale_w1_processes` đã tồn tại từ phiên làm bài trước khi tôi viết dự đoán, nên dự đoán W1/processes của tôi không hoàn toàn "mù"; matrix thì chưa từng được đo trước dự đoán. Các số dưới đây là lần chạy lại sau cùng.

## 1. Dự đoán so với số đo (speed-up so với sequential, n = 8)

| ô | dự đoán | đo | thời gian đo |
|---|---:|---:|---:|
| w1 threads | 0.95 | **0.97** | 2.97 s (seq 2.86 s) |
| w1 processes | 3.0 | **1.26** | 2.27 s |
| w1 async | 1.0 | **1.00** | 2.86 s |
| w2 threads | 4.0 | **7.63** | 0.18 s (seq 1.38 s) |
| w2 processes | 3.5 | **0.90** | 1.55 s |
| w2 async | 1.0 | **0.99** | 1.39 s |
| w3 threads | 7.0 | **7.87** | 0.82 s (seq 6.43 s) |
| w3 processes | 3.5 | **2.90** | 2.22 s |
| w3 async | 7.0 | **6.57** | 0.98 s |


### Các ô tôi đoán sai và vì sao
- **w1 processes (đoán 3.0, đo 1.26).** Sai lớn nhất. Với 16 task × ~0.18 s, 8 process `spawn` mỗi cái phải khởi động interpreter, import lại `lab.s2.workloads`/`executors` và nhận task qua pickle. Chi phí cố định đó gần bằng phần tính toán mà mỗi process nhận được (16 task / 8 process = 2 task ≈ 0.4 s). Tôi đánh giá thấp chi phí `spawn` trên Windows.
- **w2 threads (đoán 4.0, đo 7.63).** `hashlib.sha256` nhả GIL khi băm buffer lớn nên các thread chạy thật sự song song; tôi đoán memory bandwidth sẽ chặn ở ~4×, nhưng workload chỉ băm khối 1 MB đã nằm sẵn trong cache và chỉ là tính toán, nên gần tuyến tính theo số thread (12 logical core).
- **w2 processes (đoán 3.5, đo 0.90).** Như w1: 16 task × ~86 ms mỗi task quá ngắn so với spawn + pickle; tổng thời gian còn dài hơn sequential. Điều này cho thấy "dùng process cho việc CPU" không tự động tốt: việc phải đủ lớn để bù chi phí tạo process.
- **w3 processes (đoán 3.5, đo 2.90):** đúng hướng, hơi lạc quan; 96 call IO song song qua process vẫn bị spawn overhead.
- Các ô còn lại (w1 threads, w1 async, w2 async, w3 threads, w3 async) đoán đúng trong ±15%: GIL chặn threads với Python thuần; async chạy CPU inline thì tuần tự; chờ IO nhả GIL nên threads/async gần 8×.

Mẫu số rút ra: **threads** cho IO và cho thư viện C nhả GIL; **processes** chỉ khi mỗi task CPU-bound đủ nặng (hoặc batch lại); **async** cho IO nhưng vô ích với CPU (không có `await` thì không nhường).

## 2. Đường scaling W1 và định luật Amdahl

`python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8` (`results/s2/scale_w1_processes.json`):

| n | thời gian (s) | S(n) | hiệu suất S/n |
|---:|---:|---:|---:|
| 1 | 4.18 | 1.00 | 100% |
| 2 | 2.55 | 1.64 | 82% |
| 4 | 1.87 | 2.24 | 56% |
| 8 | 2.25 | 1.86 | 23% |

Từ `S(n) = 1/(s + (1−s)/n)`: giải ra `s = (1/S − 1/n)/(1 − 1/n)` được **s ≈ 0.22 (n=2) và ≈ 0.26 (n=4)**; tôi lấy **s ≈ 0.24**, nghĩa là tối đa chỉ ~4× dù có bao nhiêu process. Ở n = 8 tốc độ *giảm* (1.86 < 2.24), điều mô hình Amdahl thuần không giải thích; phần "không song song" ở đây không phải code tuần tự của tôi mà là chi phí spawn/import/pickle tăng theo số process và việc 8 process tranh core (12 logical core là SMT, ~6 core vật lý). Nên với W1 trên máy này, 4 process là hợp lý; thêm nữa tốn tiền (trong cloud: thêm replica) mà không nhanh hơn.

## 3. Chia dữ liệu (shard)

Hai lỗi của starter: (1) `hash(key)` của Python bị salt riêng từng process nên hai worker không đồng ý ai sở hữu key nào → kiện bị trùng hoặc mất; (2) khóa chỉ là mã kho nên vài kho lớn dồn vào một worker. Sửa: băm ổn định bằng `sha256` và dùng cả `parcel_id` làm khóa. Kết quả `results/s2/shard.json`: 6000 kiện, 6000 xử lý đúng một lần, 0 trùng, 0 mất, mỗi worker 1418–1546, **imbalance 1.03×** (ngưỡng 1.25).

## 4. Autoscaler: policy CPU (A) so với policy theo hàng đợi (B)

Mô phỏng cùng trace, seed 1703, `T_cold` từ S1 = 0.17 s (`results/s2/autoscale_*_sim.json`):

| policy | p95 chờ | worker-giây | giây trễ quá SLO 2 s | chi phí = worker-s + 0.2·trễ |
|---|---:|---:|---:|---:|
| A · cpu (HPA) | 171 s | 256 | 168 580 | 33 972 |
| B · queue (của tôi) | **1 s** | 410 | 0 | **410** |

Policy CPU không phản ứng (0 lần scale): worker IO-bound chỉ dùng ~15% CPU khi bận 100%, dưới ngưỡng 60%, nên CPU không bao giờ báo "quá tải" trong khi hàng đợi đã dài hàng trăm task. B tốn thêm ~60% worker-giây nhưng loại bỏ gần như toàn bộ phần trả giá cho khách chờ. `policy_queue`: ước lượng tốc độ đến = (task đang chạy + backlog tăng trong 5 s qua), cộng số worker để xả backlog trong ~1 s; worker đang `starting` được tính vào số hiện có; scale-down từng worker một và chỉ sau khi nhu cầu thấp liên tục 10 s để không trả cold start lần nữa. Đánh giá bằng grader công khai trên 6 seed (cold 10 s và 40 s): chi phí bằng 0.55–0.65 lần policy tham chiếu; tôi cũng tune và thử trên các seed 100–111 với cold 10–40 s, không hard-code theo seed công khai.

Hạn chế: `T_cold = 0.17 s` đo ở S1 quá nhỏ so với một pod thật (kéo image, init CUDA), nên khác biệt giữa hai policy trong lần chạy này chủ yếu đến từ việc CPU không phản ánh hàng đợi, không phải từ chi phí cold start. Với cold 10–40 s (grader), việc đếm worker đang khởi động quan trọng hơn nhiều.
