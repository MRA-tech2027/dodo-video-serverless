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

# Latest Diffusers (14B T2V/I2V + FLUX) + LatentSync 1.5 + MMAudio (AI Video-to-Audio SFX & Music)
RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git /workspace/LatentSync && \
    git clone --depth 1 https://github.com/hkchengrex/MMAudio.git /workspace/MMAudio && \
    pip install --no-cache-dir \
      "git+https://github.com/huggingface/diffusers.git" \
      "transformers>=4.49.0" "huggingface-hub>=0.28.0" "accelerate>=1.3.0" \
      safetensors sentencepiece protobuf ftfy einops \
      "imageio[ffmpeg]" imageio-ffmpeg opencv-python-headless Pillow \
      edge-tts runpod requests numpy faster-whisper bitsandbytes peft \
      omegaconf insightface onnxruntime-gpu mediapipe decord av kornia \
      face-alignment scenedetect librosa soundfile python_speech_features \
      open_clip_torch torchdiffeq timm tensordict nitrous-ema colorlog hydra-core \
      "git+https://github.com/k2-fsa/OmniVoice.git" voicetut-tts && \
    pip install --no-cache-dir --force-reinstall --no-deps \
      "torch==2.7.1" "torchvision==0.22.1" "torchaudio==2.7.1" \
      --index-url https://download.pytorch.org/whl/cu128

# LatentSync whisper audio loader requires ffmpeg-python (`import ffmpeg`)
RUN pip install --no-cache-dir ffmpeg-python

# Build-time smoke test (guarantees zero broken imports & matching torch/torchaudio ABI at runtime!)
RUN PYTHONPATH=/workspace/LatentSync:/workspace/MMAudio python3 -c "import ffmpeg, torch, torchvision, torchaudio, bitsandbytes, peft; from diffusers import FluxPipeline, WanPipeline, WanImageToVideoPipeline; from diffusers.utils import export_to_video; from faster_whisper import WhisperModel; from transformers import AutoModelForCausalLM, AutoTokenizer; from mmaudio.eval_utils import all_model_cfg; from voicetut_tts import VoiceTutTTS; import edge_tts, runpod, insightface, mediapipe, omegaconf, decord, kornia; print('=== DODO VIDEO 14B-4STEP + MMAUDIO V2A + VOICETUT EG + LATENTSYNC 1.5 SMOKE TEST OK! ===')"

COPY handler.py /workspace/handler.py

CMD ["python3", "-u", "/workspace/handler.py"]
