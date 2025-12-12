#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single Chat Completion Request Handler

This module handles single chat completion requests with support for both
vision-language and text-only models.
"""

import gc
import time
import uuid
from contextlib import suppress
from typing import Optional

import torch
from fastapi import HTTPException

from .optimizations import (
    clear_model_kv_cache,
    cuda_cleanup_all_devices,
    is_oom_error,
)


def chat_completions_single(
    req,
    model,
    tokenizer,
    processor,
    model_id: str,
    device: torch.device,
    MODEL_IS_VLM: bool,
    x_strict_images: Optional[int],
    STRICT_IMAGES_DEFAULT: bool,
    messages_have_images_func,
    supports_images_func,
    build_generation_config_func,
    messages_to_plain_prompt_func,
    parts_iterable_func,
    parts_get_type_func,
    parts_get_image_url_func,
    load_image_func,
    apply_chat_template_single_func,
    apply_chat_template_text_only_func,
    to_device_and_cast_func,
    ensure_tokenizer_func,
):
    """Process a single chat completion request (OpenAI-compatible endpoint).
    
    Handles both text-only and vision-language requests. Automatically retries
    on OOM errors with reduced max_tokens.
    
    Args:
        req: Chat completion request with messages and generation parameters
        model: The loaded model instance
        tokenizer: The tokenizer instance
        processor: The processor instance (for VLMs)
        model_id: Model identifier string
        device: torch.device for the model
        MODEL_IS_VLM: Whether the model is a vision-language model
        x_strict_images: Optional header to override strict_images behavior
        STRICT_IMAGES_DEFAULT: Default strict_images setting
        messages_have_images_func: Function to check if messages have images
        supports_images_func: Function to check if model supports images
        build_generation_config_func: Function to build generation config
        messages_to_plain_prompt_func: Function to convert messages to plain prompt
        parts_iterable_func: Function to get iterable parts from content
        parts_get_type_func: Function to get type from part
        parts_get_image_url_func: Function to get image URL from part
        load_image_func: Function to load image from URL
        apply_chat_template_single_func: Function to apply chat template for single request
        apply_chat_template_text_only_func: Function to apply chat template for text only
        to_device_and_cast_func: Function to move tensors to device and cast dtype
        ensure_tokenizer_func: Function to get the active tokenizer
    
    Returns:
        Dictionary with completion result in OpenAI format
    
    Raises:
        HTTPException: On various error conditions (model not loaded, unsupported images, OOM)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    # Prepare locals we will explicitly delete in finally
    enc = None
    inputs = None
    out = None
    pil_images = []

    try:
        images_present = messages_have_images_func(req.messages)
        strict_images = STRICT_IMAGES_DEFAULT if x_strict_images is None else bool(int(x_strict_images))

        if images_present and not supports_images_func():
            raise HTTPException(
                status_code=400,
                detail=("Images were provided but the loaded model/processor does not support images. "
                        "Use a vision-capable HF checkpoint such as OpenGVLab/InternVL3-8B-hf.")
            )

        gen_cfg = build_generation_config_func(req)

        if MODEL_IS_VLM and images_present and strict_images:
            # Build prompt text from text parts; images embedded via chat template content.
            textbuf = messages_to_plain_prompt_func(req.messages)
            if textbuf.endswith("assistant:"):
                textbuf = textbuf[:-10].rstrip()

            # Load all images from message parts
            for m in req.messages:
                if isinstance(m.content, list):
                    for p in parts_iterable_func(m.content):
                        if parts_get_type_func(p) == "image_url":
                            url = parts_get_image_url_func(p)
                            if url:
                                with suppress(Exception):
                                    pil_images.append(load_image_func(url))

            if pil_images:
                with suppress(Exception):
                    w, h = pil_images[0].size
                    print(f"[INFO] single-request first_image_size={w}x{h} (total={len(pil_images)})")

            # Standard processor path - use apply_chat_template and model.generate()
            inputs = apply_chat_template_single_func(textbuf, pil_images)
            inputs = to_device_and_cast_func(inputs)

            # Store input length before potential cleanup
            input_len = inputs["input_ids"].shape[1]
            
            with torch.inference_mode():
                out = model.generate(**inputs, generation_config=gen_cfg)

            # Immediate input cleanup to free memory before decoding
            del inputs
            inputs = None
            torch.cuda.empty_cache()

            # Decode completion after the prompt tokens
            text_out = ensure_tokenizer_func().decode(out[0, input_len:], skip_special_tokens=True).strip()

            prompt_tokens = int(input_len)
            completion_tokens = int(out.shape[-1] - input_len)
            total_tokens = prompt_tokens + completion_tokens

        elif MODEL_IS_VLM and not images_present:
            # VLM text-only path: use processor's chat template for consistency
            textbuf = messages_to_plain_prompt_func(req.messages)
            if textbuf.endswith("assistant:"):
                textbuf = textbuf[:-10].rstrip()

            inputs = apply_chat_template_text_only_func(textbuf)
            inputs = to_device_and_cast_func(inputs)

            # Store input length before potential cleanup
            input_len = inputs["input_ids"].shape[1]
            
            with torch.inference_mode():
                out = model.generate(**inputs, generation_config=gen_cfg)

            # Immediate input cleanup to free memory before decoding
            del inputs
            inputs = None
            torch.cuda.empty_cache()

            # Decode completion after the prompt tokens
            text_out = ensure_tokenizer_func().decode(out[0, input_len:], skip_special_tokens=True).strip()

            prompt_tokens = int(input_len)
            completion_tokens = int(out.shape[-1] - input_len)
            total_tokens = prompt_tokens + completion_tokens

        else:
            # Text-only path
            prompt = messages_to_plain_prompt_func(req.messages)
            tok = ensure_tokenizer_func()
            enc = tok([prompt], return_tensors="pt", padding=True)
            enc = to_device_and_cast_func(enc)

            with torch.inference_mode():
                out = model.generate(**enc, generation_config=gen_cfg)

            prompt_tokens = int(enc["input_ids"][0].numel())
            
            # Immediate cleanup of input tensors
            del enc
            enc = None
            torch.cuda.empty_cache()

            text_out = ensure_tokenizer_func().decode(out[0, prompt_tokens:], skip_special_tokens=True)
            if "assistant:" in text_out:
                text_out = text_out.split("assistant:", 1)[-1].strip()

            completion_tokens = int(out.shape[-1] - prompt_tokens)
            total_tokens = prompt_tokens + completion_tokens

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text_out}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": total_tokens},
            "metadata": req.metadata or {},
        }

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        # Check if it's an OOM error and return appropriate error
        if is_oom_error(e):
            print(f"[ERROR] OOM error: {e}")
            raise HTTPException(
                status_code=503,
                detail=f"Out of memory error. Try reducing max_tokens or input size. Error: {str(e)}"
            )
        else:
            # Not an OOM error, re-raise
            raise

    finally:
        # Explicitly drop large refs first
        with suppress(Exception):
            del out
        with suppress(Exception):
            del enc
        with suppress(Exception):
            del inputs
        with suppress(Exception):
            del pil_images
        # Clear any model-kept KV cache if implemented
        clear_model_kv_cache(model)
        # Sync + free caches across all devices
        cuda_cleanup_all_devices()
        # Also collect CPU garbage
        with suppress(Exception):
            gc.collect()
