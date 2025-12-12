"""InternVL Image Processing Example.

This module provides utilities for processing images and interacting with OpenAI-compatible
APIs for vision tasks. It includes functions for encoding images, building message payloads,
making API requests, and generating embeddings.
"""

import base64
import mimetypes
from pathlib import Path
from typing import List

import time
import openai

def encode_image(path: Path) -> str:
    """Convert an image file to a Base-64 data-URL suitable for OpenAI's image inputs.
    
    Args:
        path (Path): Path object pointing to the image file to encode.
        
    Returns:
        str: Base64-encoded data URL string in the format 'data:{mime_type};base64,{encoded_data}'.
    """
    mime, _ = mimetypes.guess_type(path)
    mime = mime or "application/octet-stream"
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def build_image_message(files: List[Path], text_data: str = "", additional_information: str = ""):
    """Assemble the messages payload with a prompt and image URLs.
    
    Creates a structured message format for OpenAI-compatible vision APIs with multiple images
    and optional text content. Enhanced to handle multiple images more efficiently.
    
    Args:
        files (List[Path]): List of Path objects pointing to image files to include in the message.
        text_data (str, optional): Additional text content to include in the message. Defaults to "".
        additional_information (str, optional): Extra information parameter (currently unused). Defaults to "".
        
    Returns:
        list: List of message dictionaries formatted for OpenAI chat completions API,
              containing system and user messages with image and text content.
    """
    
    prompt_text = """
            What am I looking at?
            """
    
    content = []
    
    # Add all images to content
    for img in files:
        content.append({
            "type": "image_url", 
            "image_url": {
                "url": encode_image(img),
                "detail": "high"
            }
        })
    
    # Add text data if available
    if text_data:
        content.append({
            "type": "text",
            "text": text_data
        })

    messages = [
        {"role": "system", "content": text_data},
        {"role": "user", "content": content},
    ]
    
    return messages


def make_openai_request(client, model, messages, max_tokens=1000, temperature=0.7, top_p=0.92, stream=False):
    """Make a request to the OpenAI API with the given parameters.
    
    Sends a chat completion request to an OpenAI-compatible API endpoint with configurable
    generation parameters.
    
    Args:
        client: OpenAI client instance configured with the appropriate base URL and API key.
        model (str): Model identifier to use for the completion request.
        messages (list): List of message dictionaries containing the conversation history and images.
        max_tokens (int, optional): Maximum number of tokens to generate. Defaults to 1000.
        temperature (float, optional): Sampling temperature (0.0 to 2.0). Higher values make output
                                      more random. Defaults to 0.7.
        top_p (float, optional): Nucleus sampling parameter. Defaults to 0.92.
        stream (bool, optional): Whether to stream the response. Defaults to False.
        
    Returns:
        str: The generated text content from the API response, stripped of leading/trailing whitespace.
    """

    params = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": stream
    }

    response = client.chat.completions.create(**params)
    return response.choices[0].message.content.strip()

response_client = openai.OpenAI(base_url="http://192.168.30.120:8001/v1", api_key="not-needed", timeout=60000)
payload = build_image_message([Path('quack.jpg')], text_data="Describe this image in detail.")
stime = time.time()
response = make_openai_request(response_client, model="idklol", messages=payload)
print(response)
print(f"Request took {time.time() - stime:.2f} seconds")
print(f"Characters per second: {len(response) / (time.time() - stime):.2f}")