#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GPU Architecture Detection and Memory Optimization Utilities

This module provides functions for detecting GPU architecture, selecting optimal
data types, and performing aggressive memory cleanup to prevent OOM errors.
"""

import gc
import time
from contextlib import suppress
from typing import Tuple

import torch


# GPU detection and optimization flags
GPU_OPTIMAL_DTYPE = torch.float32  # Will be set based on GPU architecture at runtime


def detect_gpu_architecture() -> Tuple[str, torch.dtype]:
    """Detect GPU architecture and return optimal dtype.
    
    Analyzes the installed GPU and selects the most efficient data type for
    tensor computations. RTX 40-series (Ada Lovelace) and most consumer GPUs
    perform better with float16, while professional GPUs like A100/H100
    benefit from bfloat16.
    
    Returns:
        Tuple of (architecture_name, optimal_dtype):
        - architecture_name: String identifying GPU architecture ("v100", "ada_lovelace", etc.)
        - optimal_dtype: torch.dtype best suited for the detected GPU
    
    Examples:
        >>> arch, dtype = detect_gpu_architecture()
        >>> print(f"Detected {arch}, using {dtype}")
        Detected ada_lovelace, using torch.float16
    """
    if not torch.cuda.is_available():
        return "cpu", torch.float32
    
    try:
        # Get first GPU properties
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name.lower()
        
        print(f"[INFO] Detected GPU: {props.name}")
        print(f"[INFO] Compute capability: {props.major}.{props.minor}")
        
        # V100 - use float16
        if "v100" in gpu_name:
            print("[INFO] V100 detected - using float16")
            return "v100", torch.float16
        
        # RTX 4060Ti, 4070, 4080, 4090 (Ada Lovelace) - use float16
        # These have limited BFloat16 support and better float16 performance
        if any(x in gpu_name for x in ["4060", "4070", "4080", "4090", "rtx 40"]):
            print("[INFO] RTX 40-series (Ada Lovelace) detected - using float16 for optimal performance")
            return "ada_lovelace", torch.float16
        
        # RTX 30-series (Ampere) - can use bfloat16 but float16 often faster
        if any(x in gpu_name for x in ["3060", "3070", "3080", "3090", "rtx 30", "a100"]):
            print("[INFO] Ampere architecture detected - using float16 for better compatibility")
            return "ampere", torch.float16
        
        # A100/A6000 - excellent bfloat16 support
        if any(x in gpu_name for x in ["a100", "a6000"]):
            print("[INFO] Professional Ampere GPU detected - using bfloat16")
            return "ampere_pro", torch.bfloat16
        
        # H100 - excellent bfloat16 support
        if "h100" in gpu_name:
            print("[INFO] H100 detected - using bfloat16")
            return "hopper", torch.bfloat16
        
        # Default: use float16 for better compatibility
        print(f"[INFO] Unknown GPU architecture - defaulting to float16")
        return "unknown", torch.float16
        
    except Exception as e:
        print(f"[WARN] Could not detect GPU architecture: {e}")
        return "unknown", torch.float16


def clear_model_kv_cache(model):
    """Clear any internal KV cache some models maintain between calls.
    
    Attempts to call the model's clear_kv_cache method if available,
    suppressing any exceptions if the method doesn't exist.
    
    Args:
        model: The model instance to clear cache for
    """
    with suppress(Exception):
        if model is not None:
            fn = getattr(model, "clear_kv_cache", None)
            if callable(fn):
                fn()


def cuda_cleanup_all_devices():
    """Aggressively free cached memory on all visible CUDA devices.
    
    Synchronizes and clears CUDA caches on every available GPU device.
    Useful for recovering from OOM conditions or ensuring clean state.
    """
    if not torch.cuda.is_available():
        return
    with suppress(Exception):
        # sync all devices first
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.synchronize()
        # clear caches on each device
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                with suppress(Exception):
                    torch.cuda.empty_cache()
                with suppress(Exception):
                    torch.cuda.ipc_collect()
                with suppress(Exception):
                    torch.cuda.reset_peak_memory_stats()


def aggressive_oom_cleanup(model):
    """Perform aggressive cleanup after OOM error.
    
    Executes a comprehensive cleanup sequence:
    1. Clear model KV cache
    2. Run garbage collection
    3. Clear CUDA caches on all devices
    4. Synchronize CUDA operations
    5. Reset peak memory statistics
    
    Called automatically on OOM errors to maximize chance of recovery.
    
    Args:
        model: The model instance to clear cache for
    """
    print("[WARN] Performing aggressive OOM cleanup...")
    
    # Clear model KV cache
    clear_model_kv_cache(model)
    
    # Force garbage collection first
    gc.collect()
    
    # Clear CUDA caches on all devices
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                with suppress(Exception):
                    torch.cuda.synchronize()
                with suppress(Exception):
                    torch.cuda.empty_cache()
                with suppress(Exception):
                    torch.cuda.ipc_collect()
                with suppress(Exception):
                    torch.cuda.reset_peak_memory_stats()
    
    # Another GC pass
    gc.collect()
    
    # Brief pause to let system stabilize
    time.sleep(0.1)
    
    print("[INFO] OOM cleanup complete")


def is_oom_error(exc: Exception) -> bool:
    """Check if an exception is an out-of-memory error.
    
    Args:
        exc: Exception to check
    
    Returns:
        True if the exception appears to be an OOM error based on its message
    """
    error_str = str(exc).lower()
    oom_indicators = [
        "out of memory",
        "cuda out of memory",
        "oom",
        "cudamalloc failed",
        "allocate",
        "memory allocation",
        "no enough memory",
        "insufficient memory",
    ]
    return any(indicator in error_str for indicator in oom_indicators)


def gpu_batch_stats() -> dict:
    """Calculate optimal batch size and collect GPU memory statistics.
    
    Analyzes current GPU memory usage and recommends an optimal batch size
    based on available headroom. Aims for ~400MB per batch item.
    
    Returns:
        Dictionary containing optimal_batch_size, memory usage stats, and GPU info
    """
    optimal = 8
    mem_used_mb = 0.0
    mem_total_mb = 0.0
    try:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        if torch.cuda.is_available():
            mem_alloc = torch.cuda.memory_allocated(idx) / (1024**2)
            mem_reserved = torch.cuda.memory_reserved(idx) / (1024**2)
            mem_total = torch.cuda.get_device_properties(idx).total_memory / (1024**2)
            mem_used_mb = max(mem_alloc, mem_reserved)
            mem_total_mb = mem_total
            if mem_total_mb > 0:
                headroom = max(0.0, 0.65 * mem_total_mb - mem_used_mb)
                optimal = max(2, min(32, int(headroom / 400)))
    except Exception:
        pass

    gpu_arch, _ = detect_gpu_architecture()
    return {
        "optimal_batch_size": int(optimal),
        "gpu_memory_used": float(mem_used_mb),
        "gpu_memory_total": float(mem_total_mb),
        "gpu_architecture": gpu_arch,
        "optimal_dtype": str(GPU_OPTIMAL_DTYPE),
        "timestamp": int(time.time()),
    }
