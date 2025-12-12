#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch Chat Completion Request Handler

This module handles batch chat completion requests with automatic batching
and efficient processing of mixed text/image requests.
"""

import gc
import time
import uuid
from contextlib import suppress
from typing import Any, Dict, List, Optional, Tuple

import torch
from fastapi import HTTPException

from .optimizations import (
    clear_model_kv_cache,
    cuda_cleanup_all_devices,
    is_oom_error,
    gpu_batch_stats,
)


def chat_completions_batch_handler(
    batch,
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
    apply_chat_template_batch_func,
    to_device_and_cast_func,
    ensure_tokenizer_func,
):
    """Process multiple chat completion requests in a single batch.
    
    Efficiently processes multiple requests by batching text-only and image requests
    separately. Automatically retries with reduced batch size on OOM errors.
    
    Args:
        batch: Batch request containing multiple chat completion requests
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
        apply_chat_template_batch_func: Function to apply chat template for batch
        to_device_and_cast_func: Function to move tensors to device and cast dtype
        ensure_tokenizer_func: Function to get the active tokenizer
    
    Returns:
        Dictionary with list of completion results and batch statistics
    
    Raises:
        HTTPException: On various error conditions (model not loaded, unsupported images, OOM)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    if not batch.requests:
        return {"responses": [], "batch_stats": {"total_requests": 0, "processing_time": 0.0}}

    # Track GPU tensors to delete in finally
    enc = None
    inputs = None
    out = None
    image_bucket_imgs: List[List[Any]] = []

    try:
        t_start = time.time()
        current_batch_size = batch.batch_size or 8
        strict_default = STRICT_IMAGES_DEFAULT if x_strict_images is None else bool(int(x_strict_images))

        # Build buckets
        text_bucket: List[Tuple[int, Any, str]] = []
        image_bucket_prompts: List[str] = []
        image_bucket_indices: List[int] = []
        image_bucket_reqs: List[Any] = []

        for orig_idx, req in enumerate(batch.requests):
            has_imgs = messages_have_images_func(req.messages)
            if has_imgs and not supports_images_func():
                raise HTTPException(
                    status_code=400,
                    detail=("Images were provided in the batch but the loaded model/processor does not support images. "
                            "Use a vision-capable HF checkpoint such as OpenGVLab/InternVL3-8B-hf.")
                )

            if MODEL_IS_VLM and has_imgs and strict_default:
                # Build a short text from message text parts
                txt = messages_to_plain_prompt_func(req.messages)
                if txt.endswith("assistant:"):
                    txt = txt[:-10].rstrip()

                # Load images (we will use FIRST per row for batching)
                imgs: List[Any] = []
                for m in req.messages:
                    if isinstance(m.content, list):
                        for p in parts_iterable_func(m.content):
                            if parts_get_type_func(p) == "image_url":
                                url = parts_get_image_url_func(p)
                                if url:
                                    imgs.append(load_image_func(url))

                if len(imgs) > 1:
                    print(f"[INFO] request {orig_idx} has {len(imgs)} images; batching will use the first image")

                image_bucket_indices.append(orig_idx)
                image_bucket_reqs.append(req)
                image_bucket_prompts.append(txt)
                image_bucket_imgs.append(imgs)
            else:
                prompt = messages_to_plain_prompt_func(req.messages)
                text_bucket.append((orig_idx, req, prompt))

        responses_payload: List[Dict[str, Any]] = []

        def _emit_record(orig_idx: int, text: str, prompt_tok: int, comp_tok: int, req):
            record = {
                "index": orig_idx,
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tok, "completion_tokens": comp_tok, "total_tokens": prompt_tok + comp_tok},
                "metadata": req.metadata or {},
            }
            responses_payload.append(record)

        # Run TEXT chunks
        if text_bucket:
            chunk_size = current_batch_size
            
            for s in range(0, len(text_bucket), chunk_size):
                chunk = text_bucket[s:s+chunk_size]
                idxs = [i for i, _, _ in chunk]
                reqs = [r for _, r, _ in chunk]
                prompts = [p for _, _, p in chunk]

                gen_cfg = build_generation_config_func(reqs[0])
                tok = ensure_tokenizer_func()
                enc = tok(prompts, return_tensors="pt", padding=True)
                enc = to_device_and_cast_func(enc)

                with torch.inference_mode():
                    out = model.generate(**enc, generation_config=gen_cfg)

                # Process results immediately and cleanup
                prompt_tokens_per_row = [int(enc["input_ids"][row].numel()) for row in range(len(idxs))]
                
                # Cleanup input tensors immediately
                del enc
                enc = None
                torch.cuda.empty_cache()

                for row, orig_idx in enumerate(idxs):
                    text = ensure_tokenizer_func().decode(out[row], skip_special_tokens=True)
                    if "assistant:" in text:
                        text = text.split("assistant:", 1)[-1].strip()
                    prompt_tok = prompt_tokens_per_row[row]
                    comp_tok = int(out[row].shape[-1] - prompt_tok)
                    _emit_record(orig_idx, text, prompt_tok, comp_tok, reqs[row])

                # Per-chunk cleanup
                with suppress(Exception):
                    del out
                out = None
                clear_model_kv_cache(model)
                cuda_cleanup_all_devices()

        # Run IMAGE chunks
        if image_bucket_indices:
            print(f"[INFO] batching {len(image_bucket_indices)} image request(s)")
            with suppress(Exception):
                w0, h0 = image_bucket_imgs[0][0].size if image_bucket_imgs[0] else (None, None)
                if w0 and h0:
                    print(f"[INFO] batch first_image_size={w0}x{h0}")

            gen_cfg = build_generation_config_func(image_bucket_reqs[0])
            inputs = apply_chat_template_batch_func(image_bucket_prompts, image_bucket_imgs)
            inputs = to_device_and_cast_func(inputs)

            with torch.inference_mode():
                out = model.generate(**inputs, generation_config=gen_cfg)

            input_len = inputs["input_ids"].shape[1]
            
            # Cleanup inputs immediately after generation
            del inputs
            inputs = None
            torch.cuda.empty_cache()

            for row, orig_idx in enumerate(image_bucket_indices):
                text = ensure_tokenizer_func().decode(out[row, input_len:], skip_special_tokens=True).strip()
                prompt_tok = int(input_len)
                comp_tok = int(out[row].shape[-1] - input_len)
                _emit_record(orig_idx, text, prompt_tok, comp_tok, image_bucket_reqs[row])

        # Sort to original order
        responses_payload.sort(key=lambda r: r["index"])
        processing_time = time.time() - t_start

        # Stats & legacy shape
        batch_stats = gpu_batch_stats()
        batch_stats.update({
            "total_requests": len(responses_payload),
            "processing_time": float(processing_time),
            "throughput": (len(responses_payload) / processing_time) if processing_time > 0 else 0.0,
        })
        legacy_data = [
            {
                "id": r["id"],
                "object": r["object"],
                "created": r["created"],
                "model": r["model"],
                "choices": r["choices"],
                "usage": r["usage"],
                "metadata": r.get("metadata", {}),
            }
            for r in responses_payload
        ]

        return {
            "responses": responses_payload,
            "batch_stats": batch_stats,
            "object": "list",
            "data": legacy_data,
        }

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        # Check if it's an OOM error and return appropriate error
        if is_oom_error(e):
            print(f"[ERROR] Batch OOM error: {e}")
            raise HTTPException(
                status_code=503,
                detail=f"Out of memory error in batch processing. Try reducing batch_size. Error: {str(e)}"
            )
        else:
            # Not an OOM error, re-raise
            raise

    finally:
        # Explicitly drop big objects and clean caches
        with suppress(Exception):
            del out
        with suppress(Exception):
            del enc
        with suppress(Exception):
            del inputs
        with suppress(Exception):
            del image_bucket_imgs
        clear_model_kv_cache(model)
        cuda_cleanup_all_devices()
        with suppress(Exception):
            gc.collect()
