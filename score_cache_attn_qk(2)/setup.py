import os
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if "TORCH_CUDA_ARCH_LIST" not in os.environ:
    # Fall back to the architecture used by the checked-in extension binaries.
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

THIS_DIR = Path(__file__).resolve().parent
FLASHINFER_INCLUDE = THIS_DIR.parent / "3rdparty" / "flashinfer" / "include"

extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "nvcc": [
        "-O3",
        "-std=c++17",
        "--use_fast_math",
        "-lineinfo",
    ],
}

setup(
    name="score_cache_attn_qk",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="score_cache_attn_qk_cpp",
            sources=["csrc/score_cache_engine.cu", "csrc/bindings.cu"],
            include_dirs=[str(FLASHINFER_INCLUDE)],
            extra_compile_args=extra_compile_args,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
