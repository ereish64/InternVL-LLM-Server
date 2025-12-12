import requests
import base64
from pathlib import Path

API_BASE_URL = "http://192.168.30.120:8001"

# Encode image to base64
img_path = Path("quack.jpg")
b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")
img_url = f"data:image/jpeg;base64,{b64}"

# Simple batch request with image
batch = {
    "requests": [
        {
            "model": "internvl3",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Help me figure out how to react to this image"},
                    {"type": "image_url", "image_url": {"url": img_url}}
                ]
            }],
            "max_tokens": 256
        },
        {
            "model": "internvl3",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in detail."},
                    {"type": "image_url", "image_url": {"url": img_url}}
                ]
            }],
            "max_tokens": 256
        },
        {
            "model": "internvl3",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What am I looking at?"},
                    {"type": "image_url", "image_url": {"url": img_url}}
                ]
            }],
            "max_tokens": 256
        },

    ],
    "batch_size": 8
}

response = requests.post(f"{API_BASE_URL}/v1/chat/completions/batch", json=batch)
result = response.json()

# Calculate total tokens and characters
total_completion_tokens = sum(r['usage']['completion_tokens'] for r in result['responses'])
total_prompt_tokens = sum(r['usage']['prompt_tokens'] for r in result['responses'])
total_tokens = sum(r['usage']['total_tokens'] for r in result['responses'])
processing_time = result['batch_stats']['processing_time']

# Calculate character count (assuming 1 token = 4 characters)
total_chars = total_completion_tokens * 4

# Print results
for i, r in enumerate(result["responses"]):
    print(f"\nQ{i+1}: {batch['requests'][i]['messages'][0]['content'][0]['text']}")
    print(f"A: {r['choices'][0]['message']['content']}")
    print(f"Tokens: {r['usage']['completion_tokens']} completion, {r['usage']['prompt_tokens']} prompt")

print(f"\n{'='*60}")
print(f"Processed {result['batch_stats']['total_requests']} requests in {processing_time:.2f}s")
print(f"Total tokens: {total_tokens} ({total_prompt_tokens} prompt + {total_completion_tokens} completion)")
print(f"Est. characters generated: {total_chars:,} (~4 chars/token)")
print(f"Tokens/sec: {total_completion_tokens / processing_time:.2f} (completion only)")
print(f"Tokens/sec: {total_tokens / processing_time:.2f} (total)")
print(f"Chars/sec: {total_chars / processing_time:.2f}")
print(f"{'='*60}")


