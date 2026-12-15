"""Build the SSA CUDA extension for the RTX 3090 (sm_86)."""

import os

from setuptools import find_packages, setup

try:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
except ImportError as exc:  # pragma: no cover - only on a machine without torch
    raise SystemExit(
        "PyTorch with CUDA is required to build the SSA extension. "
        "Install a CUDA-enabled torch on the sm_86 workstation first."
    ) from exc

ROOT = os.path.dirname(os.path.abspath(__file__))

sources = [
    "csrc/block_pool.cu",
    "csrc/block_topk.cu",
    "csrc/sparse_flash_attn.cu",
    "csrc/sparse_flash_decode.cu",
    "csrc/bindings.cpp",
]

# Target GPU: RTX 3090 = Ampere sm_86. Override with SSA_CUDA_ARCH if needed.
arch = os.environ.get("SSA_CUDA_ARCH", "86")

nvcc_flags = [
    "-O3",
    "-std=c++17",
    "--use_fast_math",
    "-lineinfo",  # keep source correlation for ncu/nsys
    "-Xptxas=-v",
    f"-gencode=arch=compute_{arch},code=sm_{arch}",
]

cxx_flags = ["-O3", "-std=c++17"]

setup(
    name="ssa",
    version="0.1.0",
    description="SubQ-style content-routed block-sparse attention in CUDA",
    packages=find_packages("python"),
    package_dir={"": "python"},
    ext_modules=[
        CUDAExtension(
            name="ssa._C",
            sources=sources,
            include_dirs=[os.path.join(ROOT, "csrc")],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
)
