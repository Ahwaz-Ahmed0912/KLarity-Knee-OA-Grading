"""Phase 1 smoke test: is PyTorch installed with a CUDA build that sees the RTX 5050?

    python scripts/gpu_check.py
"""
import platform
import sys
import time

print(f"Python {sys.version.split()[0]} on {platform.platform()}")
try:
    import torch
except ImportError:
    sys.exit("PyTorch missing. RTX 50-series: pip install torch torchvision "
             "--index-url https://download.pytorch.org/whl/cu128")
print(f"torch {torch.__version__} | CUDA build: {torch.version.cuda} | cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("No GPU visible. Check the NVIDIA driver (nvidia-smi) and that torch is a cu128 build, not +cpu.")
d = torch.cuda.get_device_properties(0)
print(f"GPU: {d.name} | {d.total_memory / 1e9:.1f} GB | compute capability {d.major}.{d.minor}")
x = torch.randn(4096, 4096, device="cuda")
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(20):
    y = x @ x
torch.cuda.synchronize()
print(f"matmul OK: {20 * 2 * 4096**3 / (time.perf_counter() - t) / 1e12:.1f} TFLOP/s (fp32)")
with torch.autocast("cuda"):
    import torchvision
    m = torchvision.models.resnet18(weights=None).cuda()
    out = m(torch.randn(8, 3, 224, 224, device="cuda"))
print(f"resnet18 forward OK, output {tuple(out.shape)}. GPU ready.")
