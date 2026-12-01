# STACK · Section 1

Machine: laptop, Windows 11, NVIDIA GeForce GTX 1650 (4 GiB, compute capability 7.5, Turing), driver 581.57. Source: `results/env.json` (`python run.py check env`).

## Chuỗi từ phần cứng đến framework

```
GTX 1650 (TU117, sm_75, 4 GiB, no bf16 tensor cores)
  └─ NVIDIA kernel driver 581.57          (Windows WDDM; reports max CUDA 13.0)
      └─ CUDA runtime 12.6                (bundled inside the PyTorch wheel, "cu126")
          └─ cuDNN 9.10.2                 (env.json: cudnn = 91002)
              └─ PyTorch 2.14.1+cu126     (kernels compiled for several sm_XX targets)
                  └─ torchvision resnet18 → lab/s1/pipeline.py → lab/s1/bench.py
```

Driver (tầng thấp nhất) quyết định *phiên bản CUDA tối đa* có thể chạy: 13.0 ≥ 12.6 nên wheel cu126 chạy được. CUDA runtime và cuDNN đi kèm wheel nên không cần cài toolkit riêng.

## Câu 1 · wheel build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, ở tầng nào?

Ví dụ wheel `cu130` trên driver chỉ hỗ trợ CUDA 12.4. Khi PyTorch khởi tạo CUDA nó gọi driver API (`cuInit`/`cudaGetDeviceCount`); driver cũ trả `CUDA driver version is insufficient for CUDA runtime version` (error 35), và `torch.cuda.is_available()` thành `False` (hoặc warning "The NVIDIA driver on your system is too old"). Lỗi nằm ở **tầng driver ↔ CUDA runtime**: runtime trong wheel đòi driver mới hơn. Cách sửa là nâng driver hoặc cài wheel có CUDA ≤ mức driver hỗ trợ (`nvidia-smi` hiện "CUDA Version" tối đa). Không phải lỗi của PyTorch hay của code người dùng.

## Câu 2 · image chỉ build cho `sm_90` chạy trên GPU của tôi (sm_75) sẽ ra sao?

`sm_90` là Hopper (H100). Binary SASS của sm_90 không chạy trên sm_75, và PTX chỉ dùng được nếu image còn chứa PTX có thể JIT cho kiến trúc thấp hơn; thường chỉ build `sm_90` thì không có PTX tương thích ngược xuống 7.5. Kết quả là `RuntimeError: CUDA error: no kernel image is available for execution on the device` (hoặc cảnh báo "GPU with CUDA capability sm_75 is not compatible with the current PyTorch installation") ngay lần chạy kernel đầu tiên. Lỗi ở **tầng binary của kernel** (compute capability của phần cứng so với kiến trúc đã biên dịch). Wheel PyTorch của tôi thì build nhiều sm nên chạy được: `torch.cuda.get_device_capability()` = (7, 5).

## Hệ quả cho các phép đo

- GTX 1650 (Turing GTX, không có tensor core thật cho fp16 như T4) nên AMP/fp16 không được hưởng lợi như trên T4; xem OPTIMISE.md.
- VRAM 4 GiB đủ cho ResNet-18 batch 64 ở 64×64.
- Cold start đo trên máy này gồm load weights + `eval()` + batch đầu tiên, không có compile.
