"""Sanity-check the GPU stack: torch sees a Blackwell card, kernels run, nvcc is present."""
import shutil
import subprocess

import torch

print(f"torch {torch.__version__}  (built for CUDA {torch.version.cuda})")
assert torch.cuda.is_available(), "CUDA not available -- check driver / CONDA_OVERRIDE_CUDA"

device_props = torch.cuda.get_device_properties(0)
compute_capability = f"sm_{device_props.major}{device_props.minor}"
print(f"GPU: {device_props.name}  {compute_capability}  {device_props.total_memory / 2**30:.1f} GiB  "
      f"{device_props.multi_processor_count} SMs")

# torch silently lacks kernels for archs it wasn't built with; catch that here instead of mid-benchmark
built_archs = torch.cuda.get_arch_list()
print(f"torch built archs: {built_archs}")
if compute_capability not in built_archs:
    print(f"WARNING: {compute_capability} not in torch arch list; expect 'no kernel image' errors")

# smoke test: fp16 matmul + SDPA on device
query = torch.randn(1, 8, 128, 64, device="cuda", dtype=torch.float16)
attn_out = torch.nn.functional.scaled_dot_product_attention(query, query, query, is_causal=True)
torch.cuda.synchronize()
print(f"SDPA smoke test ok: {tuple(attn_out.shape)}")

try:
    import triton
    print(f"triton {triton.__version__}")
except ImportError:
    print("triton not installed")

nvcc_path = shutil.which("nvcc")
if nvcc_path:
    nvcc_version = subprocess.run([nvcc_path, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    print(f"nvcc: {nvcc_version}")
else:
    print("nvcc not found (only needed for custom CUDA kernels)")
