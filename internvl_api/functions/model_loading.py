#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Model Loading Utilities

This module handles loading of vision-language models and text-only language models
with optional INT4 quantization and automatic GPU architecture optimization.
"""

import os
from contextlib import suppress
from typing import List, Optional

import torch

try:
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
    )
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

try:
    from transformers import BitsAndBytesConfig
    BNB_AVAILABLE = True
except Exception:
    BNB_AVAILABLE = False

from .optimizations import detect_gpu_architecture, GPU_OPTIMAL_DTYPE


def load_int4_model(model_path: str, gpu_ids: Optional[List[int]] = None, force_int4: bool = False, disable_flash_attn: bool = False):
    """Load a vision-language model or text LM with optional INT4 quantization.
    
    Automatically detects GPU architecture and selects optimal dtype.
    Supports both VLMs (like InternVL3) and text-only language models.
    Applies INT4 quantization if BitsAndBytes is available.
    
    Args:
        model_path: Path or Hugging Face model ID to load
        gpu_ids: Optional list of GPU IDs to use (sets CUDA_VISIBLE_DEVICES)
        force_int4: Force INT4 quantization even on GPUs where it may be slower
        disable_flash_attn: Disable Flash Attention for compatibility
    
    Returns:
        Tuple of (model, tokenizer, processor, model_id, device, MODEL_IS_VLM, GPU_OPTIMAL_DTYPE)
    
    Raises:
        RuntimeError: If transformers library is not available
    """
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError("transformers is required.")

    if gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_ids)

    # Detect GPU architecture and optimal dtype
    gpu_arch, optimal_dtype = detect_gpu_architecture()
    
    # Use detected optimal dtype
    compute_dtype = optimal_dtype if torch.cuda.is_available() else torch.float32
    print(f"[INFO] Using compute_dtype: {compute_dtype} for {gpu_arch}")

    if BNB_AVAILABLE:
        # Calculate optimal memory distribution for CPU offloading
        gpu_memory_per_device = []
        cpu_memory_gb = 32  # Conservative estimate for CPU RAM allocation
        
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                # Use 90% of available GPU memory, leave headroom for gradients/activations
                available_gb = (props.total_memory * 0.9) / (1024**3)
                gpu_memory_per_device.append(f"{available_gb:.1f}GB")
                print(f"[INFO] GPU {i} ({props.name}): {available_gb:.1f}GB allocated")
        
        # Create memory map for hybrid GPU/CPU loading
        max_memory = {}
        for i, mem in enumerate(gpu_memory_per_device):
            max_memory[i] = mem
        max_memory["cpu"] = f"{cpu_memory_gb}GB"
        
        print(f"[INFO] Memory distribution: {max_memory}")
        
        # Configure quantization with optimal dtype and CPU offloading
        # Simplified configuration to avoid meta tensor issues
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=False,  # Disable double quant to reduce complexity
            bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=True,
        )
        
        # Simplified loading config - remove problematic parameters
        quant_config = dict(
            quantization_config=quantization_config,
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
            dtype=compute_dtype,
        )
        
        # RTX 4060Ti specific: ensure we're not using unnecessary features
        if gpu_arch == "ada_lovelace":
            print("[INFO] RTX 40-series optimization: float16 with single quantization")
            # Double quant already disabled above
        
        common_kwargs = quant_config
    else:
        common_kwargs = dict(
            device_map="auto",
            dtype=compute_dtype,
            trust_remote_code=True,
        )
    
    # Apply flash attention setting globally (for all model types)
    if disable_flash_attn:
        print("[INFO] Flash Attention disabled via --disable-flash-attn")
        common_kwargs['use_flash_attn'] = False
        # Also set attn_implementation to prevent flash_attention_2
        common_kwargs['attn_implementation'] = 'eager'

    print(f"[INFO] Probing config for: {model_path}")
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    
    # Disable flash attention in the config itself for InternVL models
    if disable_flash_attn:
        if hasattr(cfg, 'use_flash_attn'):
            cfg.use_flash_attn = False
            print("[INFO] Set config.use_flash_attn = False")
        if hasattr(cfg, 'llm_config') and hasattr(cfg.llm_config, '_attn_implementation'):
            cfg.llm_config._attn_implementation = 'eager'
            print("[INFO] Set llm_config._attn_implementation = 'eager'")
        if hasattr(cfg, 'llm_config') and hasattr(cfg.llm_config, 'attn_implementation'):
            cfg.llm_config.attn_implementation = 'eager'
            print("[INFO] Set llm_config.attn_implementation = 'eager'")
    cfg_type = getattr(cfg, "model_type", None) or cfg.__class__.__name__
    has_vision = any(hasattr(cfg, a) for a in ("vision_config", "vision_tower", "image_size"))

    # Decide loader
    # Support InternVL 2.0, 2.5, 3.0, 3.5 (including Flash variants)
    use_vlm = has_vision or str(cfg_type).lower().startswith(("internvl", "internvl2", "internvl3"))
    MODEL_IS_VLM = bool(use_vlm)

    print(f"[INFO] Detected model_type={cfg_type} vision={has_vision} -> MODEL_IS_VLM={MODEL_IS_VLM}")

    model = None
    tokenizer = None
    processor = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if MODEL_IS_VLM:
        # VLM path - use AutoModelForImageTextToText (supports model.generate())
        print("[INFO] Loading VLM via AutoModelForImageTextToText")
        model = AutoModelForImageTextToText.from_pretrained(model_path, **common_kwargs)
        device = next(model.parameters()).device
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", None)
    else:
        # Text-only path
        print("[INFO] Loading text LM via AutoModelForCausalLM")
        model = AutoModelForCausalLM.from_pretrained(model_path, **common_kwargs)
        device = next(model.parameters()).device
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        processor = None

    # Ensure inference mode and apply optimizations
    with suppress(Exception):
        model.eval()
        
        # RTX 4060Ti specific optimizations
        if gpu_arch == "ada_lovelace" and hasattr(model, 'config'):
            print("[INFO] Applying RTX 40-series optimizations")
            # Use memory efficient attention
            if hasattr(model.config, 'attn_implementation'):
                model.config.attn_implementation = 'sdpa'  # Scaled dot-product attention
            # Ensure we're not using flash attention v1 (not supported well on consumer cards)
            if hasattr(model.config, 'use_flash_attention_2'):
                model.config.use_flash_attention_2 = False

    model_id = model_path
    
    # Verify dtype consistency
    actual_dtype = next(model.parameters()).dtype
    print(f"[INFO] Model loaded with dtype: {actual_dtype}")
    if actual_dtype != compute_dtype and BNB_AVAILABLE:
        print(f"[WARN] Model dtype {actual_dtype} differs from compute dtype {compute_dtype}")
        print("[INFO] This is normal for quantized models - compute will use specified dtype")

    return model, tokenizer, processor, model_id, device, MODEL_IS_VLM, optimal_dtype
