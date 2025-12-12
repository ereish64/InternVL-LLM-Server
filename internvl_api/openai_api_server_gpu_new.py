#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenAI-compatible FastAPI server for InternVL (2.0/2.5/3.0/3.5 including Flash) + text LMs (INT4 optional)
OPTIMIZED: Fixed BFloat16 bottleneck for RTX 4060Ti and similar GPUs

This module implements a FastAPI server that provides an OpenAI-compatible API
for InternVL family vision-language models (2.0/2.5/3.0/3.5/Flash) and text-only 
language models. It supports:
- INT4 quantization via BitsAndBytes for memory efficiency
- Automatic GPU architecture detection and dtype optimization
- Single and batch inference endpoints
- Vision-language models with image inputs
- Text-only language models
- Automatic OOM recovery with retry logic
- CPU offloading for large models

Key optimizations:
- Uses float16 instead of bfloat16 on RTX 40-series GPUs for better performance
- Aggressive memory cleanup to prevent OOM errors
- Adaptive batch sizing on OOM conditions
- Efficient tensor device/dtype management
"""

import argparse
import base64
import io
import os
import time
import inspect
import uuid
import gc
from typing import Any, Dict, List, Optional, Tuple, Union
from contextlib import suppress

# Force transformers to use eager attention globally when needed
# This must be set before importing transformers
if os.getenv('DISABLE_FLASH_ATTN'):
    os.environ['TRANSFORMERS_ATTN_IMPLEMENTATION'] = 'eager'

import torch
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import uvicorn

try:
    import requests as _requests
except Exception:
    _requests = None

# =========================
# Transformers + INT4 (BNB)
# =========================
try:
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        GenerationConfig,
        PreTrainedTokenizerFast,
        PreTrainedTokenizer,
    )
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False
    AutoConfig = object  # type: ignore
    AutoModel = object  # type: ignore
    AutoModelForCausalLM = object  # type: ignore
    AutoModelForImageTextToText = object  # type: ignore
    AutoProcessor = object  # type: ignore
    AutoTokenizer = object  # type: ignore
    GenerationConfig = object  # type: ignore
    PreTrainedTokenizerFast = object  # type: ignore
    PreTrainedTokenizer = object  # type: ignore

try:
    import bitsandbytes as bnb  # noqa: F401
    from transformers import BitsAndBytesConfig
    BNB_AVAILABLE = True
except Exception:
    BNB_AVAILABLE = False
    BitsAndBytesConfig = None

# Import our modular functions
from functions import (
    detect_gpu_architecture,
    clear_model_kv_cache,
    cuda_cleanup_all_devices,
    aggressive_oom_cleanup,
    is_oom_error,
    gpu_batch_stats,
    GPU_OPTIMAL_DTYPE,
    load_int4_model,
    chat_completions_single,
    chat_completions_batch_handler,
)

# =========
# Globals
# =========
app = FastAPI(title="OpenAI-compatible InternVL (2.0/2.5/3.0/3.5/Flash) API")
tokenizer: Optional[Union[PreTrainedTokenizerFast, PreTrainedTokenizer]] = None
processor = None
model = None
model_id = ""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_IS_VLM = False  # True if loaded with AutoModelForImageTextToText

# Behavior switches
STRICT_IMAGES_DEFAULT = os.environ.get("STRICT_IMAGES", "1") == "1"  # strict ON by default

# ===========
# Pydantic IO
# ===========
class ChatMessagePart(BaseModel):
    """Represents a single part of a chat message content.
    
    Can be either text or an image URL following OpenAI's multimodal message format.
    
    Attributes:
        type: The type of content, either "text" or "image_url"
        text: The text content if type is "text"
        image_url: Dictionary containing image path and optional detail level
    """
    type: str  # "text" | "image_url"
    text: Optional[str] = None
    image_url: Optional[Dict[str, Any]] = None  # {"url": "...", "detail": "high"} etc.

class ChatMessage(BaseModel):
    """Represents a single message in a chat conversation.
    
    Attributes:
        role: The role of the message sender ("system", "user", or "assistant")
        content: Either a simple string or a list of message parts (text/images)
    """
    role: str  # "system" | "user" | "assistant"
    content: Union[str, List[ChatMessagePart]]

class ChatCompletionsRequest(BaseModel):
    """Request model for chat completions endpoint.
    
    Follows OpenAI's chat completions API format with additional parameters.
    
    Attributes:
        model: Model identifier to use for generation
        messages: List of chat messages forming the conversation
        temperature: Sampling temperature (0.0-2.0), higher = more random
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling parameter
        max_tokens: Maximum tokens to generate (legacy parameter)
        max_completion_tokens: Maximum completion tokens (preferred parameter)
        stream: Whether to stream responses (not currently implemented)
        metadata: Optional metadata to pass through in response
    """
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = None
    max_tokens: Optional[int] = 256
    max_completion_tokens: Optional[int] = None
    stream: Optional[bool] = False
    metadata: Optional[Dict[str, Any]] = None  # passthrough

class BatchChatCompletionsRequest(BaseModel):
    """Request model for batch chat completions endpoint.
    
    Allows processing multiple chat completion requests in a single API call
    with automatic batching and optimization.
    
    Attributes:
        requests: List of individual chat completion requests to process
        batch_size: Number of requests to process in parallel (adjusted on OOM)
        max_concurrent_batches: Maximum concurrent batch processing (not yet used)
    """
    requests: List[ChatCompletionsRequest]
    batch_size: Optional[int] = 8
    max_concurrent_batches: Optional[int] = 1


# =================
# Utility functions
# =================

def _decode_data_uri(uri: str) -> bytes:
    """Decode a data URI to raw bytes.
    
    Args:
        uri: Data URI string in format "data:image/xxx;base64,<base64_data>"
    
    Returns:
        Decoded bytes from the base64 content
    
    Raises:
        ValueError: If URI is not properly formatted
    """
    if "," not in uri:
        raise ValueError("Invalid data URI.")
    _, b64 = uri.split(",", 1)
    return base64.b64decode(b64)

def _load_image(url: str) -> Image.Image:
    """Load an image from various sources.
    
    Supports multiple image sources:
    - Data URIs (data:image/...;base64,...)
    - File URIs (file:///path/to/image)
    - Absolute file paths (/path/to/image)
    
    Args:
        url: Image path
    
    Returns:
        PIL Image object in RGB format
    
    Raises:
        RuntimeError: If requests library is unavailable for HTTP(S) URLs
        Various IO errors: If image cannot be loaded or decoded
    """
    if url.startswith("data:image"):
        return Image.open(io.BytesIO(_decode_data_uri(url))).convert("RGB")
    if url.startswith("file://"):
        path = url[len("file://") :]
        with open(path, "rb") as f:
            return Image.open(io.BytesIO(f.read())).convert("RGB")
    if url.startswith("/") and os.path.exists(url):
        with open(url, "rb") as f:
            return Image.open(io.BytesIO(f.read())).convert("RGB")

    if _requests is None:
        raise RuntimeError("requests not available to fetch remote image URLs.")
    r = _requests.get(url, timeout=20)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")

def _parts_iterable(content) -> List[Any]:
    """Extract iterable parts from message content.
    
    Args:
        content: Message content, either a list of parts or other type
    
    Returns:
        List of message parts if content is a list, empty list otherwise
    """
    if isinstance(content, list):
        return content
    return []

def _parts_get_type(p: Any) -> Optional[str]:
    """Extract type field from a message part.
    
    Args:
        p: Message part (object or dict)
    
    Returns:
        Type string if present, None otherwise
    """
    if hasattr(p, "type"):
        return p.type
    if isinstance(p, dict):
        return p.get("type")
    return None

def _parts_get_text(p: Any) -> Optional[str]:
    """Extract text content from a message part.
    
    Args:
        p: Message part (object or dict)
    
    Returns:
        Text string if present, None otherwise
    """
    if hasattr(p, "text"):
        return p.text
    if isinstance(p, dict):
        return p.get("text")
    return None

def _parts_get_image_url(p: Any) -> Optional[str]:
    """Extract image URL from a message part.
    
    Handles OpenAI's image_url format: {"image_url": {"url": "...", "detail": "high"}}
    
    Args:
        p: Message part (object or dict)
    
    Returns:
        Image URL string if present, None otherwise
    """
    if hasattr(p, "image_url") and isinstance(p.image_url, dict):
        return p.image_url.get("url")
    if isinstance(p, dict):
        img = p.get("image_url")
        if isinstance(img, dict):
            return img.get("url")
    return None

def _messages_have_images(messages: List[ChatMessage]) -> bool:
    """Check if any message contains image content.
    
    Args:
        messages: List of chat messages to check
    
    Returns:
        True if any message contains an image_url part, False otherwise
    """
    for m in messages:
        if isinstance(m.content, list):
            for p in _parts_iterable(m.content):
                if _parts_get_type(p) == "image_url" and _parts_get_image_url(p):
                    return True
    return False

def _ensure_tokenizer():
    """Get the active tokenizer.
    
    Prefers the tokenizer from the processor if available (VLM path),
    otherwise returns the standalone tokenizer (InternVL 3.5 or text-only path).
    
    Returns:
        PreTrainedTokenizer or PreTrainedTokenizerFast instance, or None
    """
    global tokenizer, processor
    # First try standalone tokenizer (for InternVL 3.5 and text-only models)
    if tokenizer is not None:
        return tokenizer
    # Fall back to processor tokenizer if available
    if processor is not None and hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        return processor.tokenizer
    return None

def _supports_images() -> bool:
    """Check if the loaded model supports image inputs.
    
    Returns:
        True if model is a VLM with a processor, False otherwise
    """
    return bool(MODEL_IS_VLM and processor is not None)

def _messages_to_plain_prompt(messages: List[ChatMessage]) -> str:
    """Convert chat messages to plain text prompt format.
    
    Concatenates messages into a text-only prompt suitable for text-only models.
    System messages are extracted as a prefix, and user/assistant messages are
    formatted as "role: content" pairs.
    
    Args:
        messages: List of chat messages to convert
    
    Returns:
        Formatted prompt string ending with "assistant:" to prompt completion
    """
    system_prefix = ""
    text_parts: List[str] = []
    for m in messages:
        if isinstance(m.content, str):
            if m.role == "system":
                if m.content.strip():
                    system_prefix = (system_prefix + "\n" + m.content.strip()).strip()
            else:
                if m.content.strip():
                    text_parts.append(f"{m.role}: {m.content.strip()}")
        else:
            for p in _parts_iterable(m.content):

                if _parts_get_type(p) == "text":
                    txt = _parts_get_text(p)
                    if txt and txt.strip():
                        text_parts.append(f"{m.role}: {txt.strip()}")
    body = "\n".join(text_parts)
    prompt = (system_prefix + ("\n\n" + body if body else "")) if system_prefix else body
    prompt = (prompt + "\nassistant:").strip() if prompt else "assistant:"
    return prompt

def _build_generation_config(req: ChatCompletionsRequest) -> GenerationConfig:
    """Build a GenerationConfig from request parameters.
    
    Args:
        req: Chat completion request containing generation parameters
    
    Returns:
        GenerationConfig object configured with temperature, top_p, top_k,
        max_new_tokens, and appropriate token IDs
    """
    temperature = float(req.temperature if req.temperature is not None else 0.7)
    do_sample = temperature > 0.0
    top_p = float(req.top_p if req.top_p is not None else 0.9)
    top_k = int(req.top_k) if req.top_k is not None else None
    mnt = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
    max_new_tokens = int(mnt if mnt is not None else 256)
    
    tok = _ensure_tokenizer()
    pad_id = None
    eos_id = None
    if tok is not None:
        eos_id = getattr(tok, "eos_token_id", None)
        pad_id = getattr(tok, "pad_token_id", None) or eos_id

    config_kwargs = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "no_repeat_ngram_size": 2,
    }
    
    if top_k is not None:
        config_kwargs["top_k"] = top_k
    
    config = GenerationConfig(**config_kwargs)
    
    return config

# -------------------------------
# HF-native encoding for VLM path
# -------------------------------

def _apply_chat_template_single(prompt_text: str, pil_images: List[Image.Image]):
    """Build HF-style messages with images + text and apply the model's chat template.
    
    Creates a properly formatted input for vision-language models by combining
    images and text into the model's expected chat template format.
    
    Args:
        prompt_text: Text content of the prompt
        pil_images: List of PIL Image objects to include
    
    Returns:
        Dictionary with tokenized inputs ready for model.generate()
    """
    content: List[Dict[str, Any]] = []
    
    for im in pil_images:
        content.append({"type": "image", "image": im})
    
    if prompt_text.strip():
        content.append({"type": "text", "text": prompt_text})
    
    messages = [{"role": "user", "content": content}]
    
    inputs = processor.apply_chat_template(
        [messages],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    return inputs

def _apply_chat_template_text_only(prompt_text: str):
    """Apply chat template for text-only requests to VLM models.
    
    Processes text-only prompts through a VLM's chat template without images.
    
    Args:
        prompt_text: Text content of the prompt
    
    Returns:
        Dictionary with tokenized inputs ready for model.generate()
    """
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
    
    inputs = processor.apply_chat_template(
        [messages],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    return inputs

def _apply_chat_template_batch(prompts: List[str], imgs_list: List[List[Image.Image]]):
    """Apply chat template to a batch of prompts with images.
    
    Batched version for processing multiple prompts simultaneously. Takes the
    first image from each list for stability in batch processing.
    
    Args:
        prompts: List of text prompts (one per batch item)
        imgs_list: List of image lists (one image list per batch item)
    
    Returns:
        Dictionary with batched tokenized inputs ready for model.generate()
    """
    convs: List[List[Dict[str, Any]]] = []
    batch_size = len(prompts)
    
    for i, (p, imgs) in enumerate(zip(prompts, imgs_list)):
        content: List[Dict[str, Any]] = []
        if imgs:
            img = imgs[0]
            content.append({"type": "image", "image": img})
        if p.strip():
            content.append({"type": "text", "text": p})
        convs.append([{"role": "user", "content": content}])

    inputs = processor.apply_chat_template(
        convs,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    
    return inputs

def _to_device_and_cast(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Move tensors to model device and cast to appropriate dtype.
    
    OPTIMIZED: Only performs conversions when necessary to avoid unnecessary
    dtype conversions that cause performance bottlenecks, especially with
    BFloat16 on RTX 40-series GPUs.
    
    Args:
        inputs: Dictionary of tensors and other values from processor/tokenizer
    
    Returns:
        Dictionary with tensors moved to correct device and dtype
    """
    global GPU_OPTIMAL_DTYPE
    out: Dict[str, Any] = {}
    
    # Get model dtype once
    model_dtype = next(model.parameters()).dtype
    
    for k, v in inputs.items():
        if torch.is_tensor(v):
            # Already on correct device and dtype? Skip conversion!
            if v.device == model.device and (not torch.is_floating_point(v) or v.dtype == model_dtype):
                out[k] = v
            elif torch.is_floating_point(v):
                # Only convert if actually needed
                if v.dtype != model_dtype:
                    out[k] = v.to(model.device, dtype=model_dtype)
                else:
                    out[k] = v.to(model.device)
            else:
                # Integer tensors
                out[k] = v.to(model.device)
        else:
            out[k] = v
    
    return out

# All utility functions are now imported from the functions module

# =========
# Endpoints
# =========

# CORS (loose by default; tighten if exposing to public)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/v1/debug/info")
def debug_info():
    """Get debug information about the server and loaded model.
    
    Returns:
        Dictionary containing capabilities, model info, GPU architecture, and dtype settings
    """
    created_ts = int(time.time())
    supports = _supports_images()
    gpu_arch, optimal_dtype = detect_gpu_architecture()
    return {
        "object": "list",
        "data": [
            {
                "id": "capabilities",
                "object": "capabilities",
                "created": created_ts,
                "supports_images": supports,
                "strict_images_default": bool(STRICT_IMAGES_DEFAULT),
                "model_id": model_id or "unknown",
                "device": str(device),
                "is_vlm": bool(MODEL_IS_VLM),
                "model_dtype": str(getattr(model, "dtype", "unknown")),
                "gpu_architecture": gpu_arch,
                "optimal_dtype": str(optimal_dtype),
                "compute_dtype": str(GPU_OPTIMAL_DTYPE),
            }
        ],
    }

@app.get("/v1/models")
def list_models():
    """List available models (OpenAI-compatible endpoint).
    
    Returns:
        Dictionary with model information in OpenAI format
    """
    created_ts = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": model_id or "OpenGVLab/InternVL3-8B-hf",
                "object": "model",
                "created": created_ts,
                "owned_by": "local",
            }
        ]
    }

@app.get("/v1/batch/stats")
def batch_stats_v1():
    """Get batch processing statistics and recommendations.
    
    Returns:
        GPU memory stats and optimal batch size recommendation
    """
    return gpu_batch_stats()

# Alias for clients probing "/batch/stats"
@app.get("/batch/stats")
def batch_stats_alias():
    """Alias endpoint for batch statistics (same as /v1/batch/stats).
    
    Returns:
        GPU memory stats and optimal batch size recommendation
    """
    return gpu_batch_stats()


@app.post("/v1/chat/completions")
def chat_completions(
    req: ChatCompletionsRequest,
    x_strict_images: Optional[int] = Header(None, convert_underscores=False),
):
    """Process a single chat completion request (OpenAI-compatible endpoint)."""
    return chat_completions_single(
        req,
        model,
        tokenizer,
        processor,
        model_id,
        device,
        MODEL_IS_VLM,
        x_strict_images,
        STRICT_IMAGES_DEFAULT,
        _messages_have_images,
        _supports_images,
        _build_generation_config,
        _messages_to_plain_prompt,
        _parts_iterable,
        _parts_get_type,
        _parts_get_image_url,
        _load_image,
        _apply_chat_template_single,
        _apply_chat_template_text_only,
        _to_device_and_cast,
        _ensure_tokenizer,
    )


@app.post("/v1/chat/completions/batch")
def chat_completions_batch(
    batch: BatchChatCompletionsRequest,
    x_strict_images: Optional[int] = Header(None, convert_underscores=False),
):
    """Process multiple chat completion requests in a single batch."""
    return chat_completions_batch_handler(
        batch,
        model,
        tokenizer,
        processor,
        model_id,
        device,
        MODEL_IS_VLM,
        x_strict_images,
        STRICT_IMAGES_DEFAULT,
        _messages_have_images,
        _supports_images,
        _build_generation_config,
        _messages_to_plain_prompt,
        _parts_iterable,
        _parts_get_type,
        _parts_get_image_url,
        _load_image,
        _apply_chat_template_batch,
        _to_device_and_cast,
        _ensure_tokenizer,
    )


# OLD IMPL REMOVED - Now using modular functions

# ==========
# CLI / Main
# ==========

def parse_args():
    """Parse command-line arguments.
    
    Returns:
        Namespace with parsed arguments for model loading and server configuration
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpu-ids", type=str, default="")
    ap.add_argument("--force-int4", action="store_true", 
                   help="Force INT4 quantization even on RTX 40-series (saves memory but slower)")
    ap.add_argument("--disable-flash-attn", action="store_true",
                   help="Disable Flash Attention (use if encountering compatibility issues)")
    return ap.parse_args()

def main():
    """Main entry point for the server.
    
    Parses arguments, loads the model, and starts the FastAPI server with uvicorn.
    """
    global model, tokenizer, processor, model_id, device, MODEL_IS_VLM
    
    args = parse_args()
    
    # Set environment variable for flash attention if requested
    if args.disable_flash_attn:
        os.environ['DISABLE_FLASH_ATTN'] = '1'
        os.environ['TRANSFORMERS_ATTN_IMPLEMENTATION'] = 'eager'
        print("[INFO] Set TRANSFORMERS_ATTN_IMPLEMENTATION=eager")
    
    gpu_ids = None
    if args.gpu_ids.strip():
        try:
            gpu_ids = [int(x) for x in args.gpu_ids.split(",") if x.strip()]
        except Exception:
            print("[WARN] Invalid --gpu-ids, ignoring.")
    
    # Load model and update global variables
    model, tokenizer, processor, model_id, device, MODEL_IS_VLM, _ = load_int4_model(
        args.model_path, 
        gpu_ids=gpu_ids, 
        force_int4=args.force_int4, 
        disable_flash_attn=args.disable_flash_attn
    )
    
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()