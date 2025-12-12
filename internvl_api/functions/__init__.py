#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Functions package for InternVL API server.

This package contains modular components for the OpenAI-compatible API server:
- optimizations: GPU detection and memory management
- model_loading: Model loading utilities
- single_requests: Single chat completion handlers
- batch_processing: Batch chat completion handlers
"""

from .optimizations import (
    detect_gpu_architecture,
    clear_model_kv_cache,
    cuda_cleanup_all_devices,
    aggressive_oom_cleanup,
    is_oom_error,
    gpu_batch_stats,
    GPU_OPTIMAL_DTYPE,
)

from .model_loading import load_int4_model

from .single_requests import chat_completions_single

from .batch_processing import chat_completions_batch_handler

__all__ = [
    'detect_gpu_architecture',
    'clear_model_kv_cache',
    'cuda_cleanup_all_devices',
    'aggressive_oom_cleanup',
    'is_oom_error',
    'gpu_batch_stats',
    'GPU_OPTIMAL_DTYPE',
    'load_int4_model',
    'chat_completions_single',
    'chat_completions_batch_handler',
]
