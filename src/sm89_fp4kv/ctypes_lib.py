"""ctypes loader and auto-builder for libsm89_fp4kv.so."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_LIB_CACHE: ctypes.CDLL | None = None


def _resolve_build_dir() -> Path:
    env_dir = os.environ.get("SM89_FP4KV_BUILD_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return REPO_ROOT / "build" / "sm_89"


def ensure_shared_lib() -> Path:
    explicit_lib = os.environ.get("SM89_FP4KV_LIB_PATH", "").strip()
    if explicit_lib:
        lib_path = Path(explicit_lib).expanduser().resolve()
        if lib_path.is_file():
            return lib_path

    build_dir = _resolve_build_dir()
    lib_path = build_dir / "libsm89_fp4kv.so"
    cu_src = REPO_ROOT / "csrc" / "sm89_fp4kv_kernels.cu"
    hdr_src = REPO_ROOT / "include" / "sm89_fp4kv.hpp"

    if lib_path.is_file():
        lib_mtime = lib_path.stat().st_mtime
        if lib_mtime >= cu_src.stat().st_mtime and lib_mtime >= hdr_src.stat().st_mtime:
            return lib_path

    build_dir.mkdir(parents=True, exist_ok=True)
    cuda_root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA")
    if not cuda_root:
        try:
            from torch.utils.cpp_extension import CUDA_HOME as TORCH_CUDA_HOME
            cuda_root = TORCH_CUDA_HOME
        except Exception:
            cuda_root = None
    cuda_root = cuda_root or "/usr/local/cuda"
    nvcc = shutil.which("nvcc") or str(Path(cuda_root) / "bin" / "nvcc")
    cxx = os.environ.get("CXX", "").strip()
    if not cxx:
        conda_cxx = Path(nvcc).resolve().parent / "x86_64-conda-linux-gnu-g++"
        cxx = str(conda_cxx) if conda_cxx.is_file() else (shutil.which("g++") or "g++")

    arch = os.environ.get("SM89_FP4KV_ARCH", "sm_89").strip()
    ptx = arch.replace("sm_", "compute_")
    cmd = [
        nvcc,
        f"-I{REPO_ROOT / 'include'}",
        "-std=c++17",
        "-O3",
        "-gencode",
        f"arch={ptx},code={arch}",
        "-gencode",
        f"arch={ptx},code={ptx}",
        "-ccbin",
        cxx,
        "-Xcompiler=-Wall,-Wextra,-fPIC",
        "-shared",
        str(cu_src),
        "-o",
        str(lib_path),
    ]
    subprocess.run(cmd, check=True)
    return lib_path


def get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib = ctypes.CDLL(str(ensure_shared_lib()))
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cl = ctypes.c_int64
    cf = ctypes.c_float

    lib.sm89_write_kv_paged_bf16.argtypes = [
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, ci, vp,
    ]
    lib.sm89_write_kv_paged_bf16.restype = ci

    lib.sm89_append_decode_kv_batch_bf16.argtypes = [
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, ci, vp,
    ]
    lib.sm89_append_decode_kv_batch_bf16.restype = ci

    lib.sm89_demote_fp8_pages_to_fp4.argtypes = [
        vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        ci, ci, vp,
    ]
    lib.sm89_demote_fp8_pages_to_fp4.restype = ci

    lib.sm89_paged_decode_attention_bf16.argtypes = [
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        ci, ci, ci, ci, ci, cf, ci, ci, vp,
    ]
    lib.sm89_paged_decode_attention_bf16.restype = ci

    lib.sm89_vllm_reshape_and_cache_bf16.argtypes = [
        vp, cl, vp, cl, vp,
        vp, vp, vp, vp, ci, ci,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, vp,
    ]
    lib.sm89_vllm_reshape_and_cache_bf16.restype = ci

    lib.sm89_vllm_paged_attention_bf16.argtypes = [
        vp, cl, vp, vp, ci, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, cl,
        ci, ci, ci, ci, ci, ci, cf, ci, ci, vp,
    ]
    lib.sm89_vllm_paged_attention_bf16.restype = ci

    lib.sm89_pd_pack_pages.argtypes = [
        vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, ci, ci, vp,
    ]
    lib.sm89_pd_pack_pages.restype = ci

    lib.sm89_pd_unpack_pages.argtypes = [
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, vp,
    ]
    lib.sm89_pd_unpack_pages.restype = ci

    lib.sm89_vllm_reshape_and_cache_aosoa_bf16.argtypes = [
        vp, cl, vp, cl, vp,
        vp, vp, vp, vp, ci, ci,
        vp,
        vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, vp,
    ]
    lib.sm89_vllm_reshape_and_cache_aosoa_bf16.restype = ci

    lib.sm89_vllm_paged_attention_aosoa_bf16.argtypes = [
        vp, cl, vp, vp, ci, vp, vp,
        vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, cl,
        ci, ci, ci, ci, ci, ci, cf, ci, ci, vp,
    ]
    lib.sm89_vllm_paged_attention_aosoa_bf16.restype = ci

    lib.sm89_encode_voronoi_residual_pages.argtypes = [
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp,
        ci, ci, ci, ci, vp,
    ]
    lib.sm89_encode_voronoi_residual_pages.restype = ci

    lib.sm89_reconstruct_voronoi_residual_pages.argtypes = [
        vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, vp,
    ]
    lib.sm89_reconstruct_voronoi_residual_pages.restype = ci

    lib.sm89_count_bitexact_sentinel_escapes.argtypes = [
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp,
        ci, ci, ci, ci, vp,
    ]
    lib.sm89_count_bitexact_sentinel_escapes.restype = ci

    lib.sm89_encode_bitexact_sentinel_pages.argtypes = [
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp,
        ci, ci, ci, ci, vp,
    ]
    lib.sm89_encode_bitexact_sentinel_pages.restype = ci

    lib.sm89_reconstruct_bitexact_sentinel_pages.argtypes = [
        vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp,
        ci, ci, ci, ci, vp,
    ]
    lib.sm89_reconstruct_bitexact_sentinel_pages.restype = ci

    lib.sm89_paged_decode_attention_lse_bf16.argtypes = [
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, ci, cf, ci, ci, vp,
    ]
    lib.sm89_paged_decode_attention_lse_bf16.restype = ci

    lib.sm89_paged_chunk_prefill_fp4_bf16.argtypes = [
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, cf, ci, ci, vp,
    ]
    lib.sm89_paged_chunk_prefill_fp4_bf16.restype = ci

    lib.sm89_vllm_paged_chunk_prefill_aosoa_bf16.argtypes = [
        vp, cl, vp, vp, ci, vp, vp,
        vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, cl,
        ci, ci, ci, ci, ci, ci, ci, cf, ci, ci, vp,
    ]
    lib.sm89_vllm_paged_chunk_prefill_aosoa_bf16.restype = ci

    lib.sm89_reconstruct_voronoi_focal_pages.argtypes = [
        vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, vp,
    ]
    lib.sm89_reconstruct_voronoi_focal_pages.restype = ci

    lib.sm89_reconstruct_bitexact_focal_pages.argtypes = [
        vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, vp,
    ]
    lib.sm89_reconstruct_bitexact_focal_pages.restype = ci

    _LIB_CACHE = lib
    return lib
