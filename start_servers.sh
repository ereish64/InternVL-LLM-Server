CUDA_VISIBLE_DEVICES=0 venv/bin/python3 openai_api_server_gpu_new.py --model-path OpenGVLab/InternVL3_5-8B-hf --host 0.0.0.0 --port 8000 &
CUDA_VISIBLE_DEVICES=1 venv/bin/python3 openai_api_server_gpu_new.py --model-path OpenGVLab/InternVL3_5-8B-hf --host 0.0.0.0 --port 8001 &
CUDA_VISIBLE_DEVICES=2 venv/bin/python3 openai_api_server_gpu_new.py --model-path OpenGVLab/InternVL3_5-8B-hf --host 0.0.0.0 --port 8002 &
#CUDA_VISIBLE_DEVICES=3 venv-cu11/bin/python3 openai_api_server_gpu_new.py --model-path OpenGVLab/InternVL3-8B-hf --host 0.0.0.0 --port 8003 &
#CUDA_VISIBLE_DEVICES=4 venv/bin/python3 openai_api_server_gpu_new.py --model-path OpenGVLab/InternVL3-8B-hf --host 0.0.0.0 --port 8004 &
#venv/bin/python3 openai_api_server_cpu.py --model-path OpenGVLab/InternVL3-8B-Instruct --host 0.0.0.0 --port 8005 &
#venv/bin/python3 openai_api_server_cpu.py --model-path OpenGVLab/InternVL3-8B-Instruct --host 0.0.0.0 --port 8006 &
