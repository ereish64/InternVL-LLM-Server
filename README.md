# InternVL3(.5) OpenAI-compatible FastAPI Server
This repository contains an example implementation of an OpenAI-compatible API server using FastAPI that uses InternVL3 type models for image and text processing.

## Sending images to the API
The Language Model tokenizer takes in images in base64 format. An example of how to encode images to base64 and send them to the API is provided in `internvl_image_processing_example.py` encode_image function.
Images can be combined with text prompts in the same message. The LLM can accept up to 10 images in a single message, however the GPU's VRAM may max out before then.

## Batch requests
Single requests to the LLM server don't fully utilize the GPU. To maximize throughput, batch requests can be sent to the server by sending a list of requests to the `/v1/chat/completions/batch` endpoint. See `test_batch_api.py` for an example of how to send batch requests.

## Performance Metrics
On an Nvidia Tesla V100 GPU, InternVL3.5 processes a text prompt with a single image at approximately 27 characters per second. When batching requests on the same GPU, throughput increases to around 52.5 characters per second with a batch size of 3.