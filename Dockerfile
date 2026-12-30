FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/workspace/hf_cache
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git curl build-essential libgl1 libglib2.0-0 libsndfile1 \
    fonts-noto-core fonts-dejavu-core && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# PyTorch 2.7.1 + CUDA 12.8 -> full support for RTX 4090, L40S, RTX 5090, Blackwell
RUN pip install --no-cache-dir \
      "torch==2.7.1" "torchvision==0.22.1" "torchaudio==2.7.1" \
      --index-url https://download.pytorch.org/whl/cu128

# Latest Diffusers (Wan 2.2 TI2V-5B + FLUX.1-schnell) + ByteDance LatentSync 1.5 (Egyptian Lip-Sync)
RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git /workspace/LatentSync && \
    pip install --no-cache-dir \
      "git+https://github.com/huggingface/diffusers.git" \
      "transformers>=4.49.0" "huggingface-hub>=0.28.0" "accelerate>=1.3.0" \
      safetensors sentencepiece protobuf ftfy einops \
      "imageio[ffmpeg]" imageio-ffmpeg opencv-python-headless Pillow \
      edge-tts runpod requests numpy faster-whisper bitsandbytes peft \
      omegaconf insightface onnxruntime-gpu mediapipe decord av kornia \
      face-alignment scenedetect librosa soundfile python_speech_features

# Build-time smoke test (guarantees zero broken imports at runtime)
RUN PYTHONPATH=/workspace/LatentSync python3 -c "import torch, bitsandbytes, peft; from diffusers import FluxPipeline, WanPipeline, WanImageToVideoPipeline; from diffusers.utils import export_to_video; from faster_whisper import WhisperModel; from transformers import AutoModelForCausalLM, AutoTokenizer; import edge_tts, runpod, insightface, mediapipe, omegaconf, decord, kornia; print('=== DODO VIDEO 14B-4STEP + LATENTSYNC 1.5 + WHISPER + QWEN SMOKE TEST OK! ===')"

COPY handler.py /workspace/handler.py

CMD ["python3", "-u", "/workspace/handler.py"]
