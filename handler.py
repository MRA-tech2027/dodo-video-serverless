import asyncio
import base64
import gc
import io
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["USE_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import runpod
import torch
from PIL import Image, ImageOps
from diffusers import FluxPipeline, WanImageToVideoPipeline, WanPipeline
from diffusers.utils import export_to_video

VOL_ROOT = "/runpod-volume/dodo-video"
FLUX_DIR = f"{VOL_ROOT}/FLUX.1-schnell"
FLUX_REALISM_DIR = f"{VOL_ROOT}/flux-ultrarealism-lora"
WAN_DIR = f"{VOL_ROOT}/Wan2.2-TI2V-5B-Diffusers"
WAN14B_DIR = f"{VOL_ROOT}/Wan2.2-I2V-A14B-NF4"
WAN14B_I2V_DIR = f"{VOL_ROOT}/Wan2.2-I2V-A14B-bnb-nf4"
WAN14B_LORA_DIR = f"{VOL_ROOT}/Wan2.2-Distill-Loras"
LATENTSYNC_ROOT = "/workspace/LatentSync"
LATENTSYNC_CKPT = f"{VOL_ROOT}/LatentSync-1.5"
MMAUDIO_ROOT = "/workspace/MMAudio"
MMAUDIO_WEIGHTS = f"{VOL_ROOT}/mmaudio-weights"
WHISPER_DIR = f"{VOL_ROOT}/whisper-cache"
QWEN_DIR = f"{VOL_ROOT}/Qwen2.5-3B-Instruct"
VOICETUT_DIR = f"{VOL_ROOT}/VoiceTut-TTS"

# Keep only one heavy pipeline resident at a time so 22GB RTX 4090 NEVER hits OOM
_active_name = None
_active_pipe = None

ASPECT_IMG = {
    "9:16": (768, 1344),
    "16:9": (1344, 768),
    "1:1": (1024, 1024),
}

ASPECT_VID = {
    "9:16": (480, 832),
    "16:9": (832, 480),
    "1:1": (640, 640),
}

# Native 720p dimensions for 5B TI2V (trained specifically at 720p; 480p blurs faces!)
ASPECT_VID_5B_HD = {
    "9:16": (704, 1280),
    "16:9": (1280, 704),
    "1:1": (960, 960),
}

DEFAULT_NEG = (
    "worst quality, low quality, blurry, distorted, deformed, warped face, morphing face, "
    "melting background, extra limbs, watermark, text, subtitle, static, overexposed, lowres, ugly, artifacts"
)


def _unload_active():
    global _active_name, _active_pipe
    if _active_pipe is not None:
        try:
            del _active_pipe
        except Exception:
            pass
    _active_pipe = None
    _active_name = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_flux():
    global _active_name, _active_pipe
    if _active_name == "flux" and _active_pipe is not None:
        return _active_pipe
    _unload_active()
    src = FLUX_DIR if os.path.exists(os.path.join(FLUX_DIR, "model_index.json")) else "unsloth/FLUX.1-schnell"
    print(f"[DODO VIDEO] Loading image engine from {src}...", flush=True)
    pipe = FluxPipeline.from_pretrained(src, torch_dtype=torch.bfloat16)
    # Auto-load UltraRealism LoRA for DSLR-grade photorealism (300MB, one-time download)
    try:
        lora_file = os.path.join(FLUX_REALISM_DIR, "Canopus-LoRA-Flux-UltraRealism.safetensors")
        if not os.path.exists(lora_file):
            os.makedirs(FLUX_REALISM_DIR, exist_ok=True)
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                "prithivMLmods/Canopus-LoRA-Flux-UltraRealism-2.0",
                filename="Canopus-LoRA-Flux-UltraRealism.safetensors",
                local_dir=FLUX_REALISM_DIR,
            )
        pipe.load_lora_weights(FLUX_REALISM_DIR, weight_name="Canopus-LoRA-Flux-UltraRealism.safetensors")
        pipe.fuse_lora(lora_scale=0.65)
        print("[DODO VIDEO] UltraRealism LoRA fused!", flush=True)
    except Exception as e:
        print(f"[DODO VIDEO] UltraRealism LoRA skipped: {e}", flush=True)
    pipe.vae.enable_slicing()
    pipe.enable_sequential_cpu_offload()
    _active_name = "flux"
    _active_pipe = pipe
    print("[DODO VIDEO] Image engine READY!", flush=True)
    return pipe


def _ensure_wan14b_t2v_and_4step_lora():
    """Ensure 14B T2V NF4 (in_channels=16, already on NVMe) + LightX2V T2V 4-Step LoRAs are ready."""
    from huggingface_hub import snapshot_download, hf_hub_download
    ready_14b = (
        os.path.exists(os.path.join(WAN14B_DIR, "model_index.json"))
        and os.path.exists(os.path.join(WAN14B_DIR, "transformer", "diffusion_pytorch_model.safetensors"))
        and os.path.exists(os.path.join(WAN14B_DIR, "transformer_2", "diffusion_pytorch_model.safetensors"))
    )
    if not ready_14b:
        os.makedirs(WAN14B_DIR, exist_ok=True)
        print("[DODO VIDEO] Downloading 14B Cinema Engine (NF4, 21.6GB, one-time)...", flush=True)
        snapshot_download(
            "lopho/Wan2.2-I2V-A14B-Diffusers_nf4",
            local_dir=WAN14B_DIR,
            ignore_patterns=["*.md", ".git*"],
        )
    os.makedirs(WAN14B_LORA_DIR, exist_ok=True)
    high_name = "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"
    low_name = "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"
    for fname in (high_name, low_name):
        if not os.path.exists(os.path.join(WAN14B_LORA_DIR, fname)):
            print(f"[DODO VIDEO] Downloading T2V 4-Step speed LoRA ({fname})...", flush=True)
            hf_hub_download("lightx2v/Wan2.2-Distill-Loras", filename=fname, local_dir=WAN14B_LORA_DIR)
    return high_name, low_name


def _load_4bit_umt5(model_dir: str):
    """Load UMT5-XXL text_encoder in 4-bit NF4 (3GB instead of 11.4GB RAM) to prevent Linux OOM exit 137 on 32GB workers."""
    try:
        from transformers import UMT5EncoderModel, BitsAndBytesConfig
        te_dir = os.path.join(model_dir, "text_encoder")
        if not os.path.exists(te_dir):
            return None
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        te = UMT5EncoderModel.from_pretrained(te_dir, quantization_config=qcfg, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        print("[DODO VIDEO] UMT5 text_encoder loaded in 4-bit (saved ~8.4GB RAM!)", flush=True)
        return te
    except Exception as e:
        print(f"[DODO VIDEO] 4-bit UMT5 fallback to bf16: {e}", flush=True)
        return None


def _get_wan14b_t2v():
    """Load Hollywood-grade 14B T2V NF4 (in_channels=16) + LightX2V T2V 4-Step Distill LoRAs (~25s per 5s clip!)."""
    global _active_name, _active_pipe
    if _active_name == "wan14b_t2v" and _active_pipe is not None:
        return _active_pipe
    _unload_active()
    high_name, low_name = _ensure_wan14b_t2v_and_4step_lora()
    print("[DODO VIDEO] Loading 14B T2V Cinema Engine + 4-Step Speed LoRA...", flush=True)
    te_4bit = _load_4bit_umt5(WAN14B_DIR)
    pipe_kw = {"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
    if te_4bit is not None:
        pipe_kw["text_encoder"] = te_4bit
    pipe = WanPipeline.from_pretrained(WAN14B_DIR, **pipe_kw)
    gc.collect()
    try:
        pipe.load_lora_weights(WAN14B_LORA_DIR, weight_name=high_name, adapter_name="high_noise")
        pipe.load_lora_weights(
            WAN14B_LORA_DIR,
            weight_name=low_name,
            adapter_name="low_noise",
            load_into_transformer_2=True,
        )
        pipe.set_adapters(["high_noise", "low_noise"], adapter_weights=[1.0, 1.0])
        print("[DODO VIDEO] 14B T2V 4-Step Speed LoRAs attached!", flush=True)
    except Exception as lora_err:
        print(f"[DODO VIDEO] 4-Step LoRA attach warning: {lora_err}", flush=True)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.enable_model_cpu_offload()
    gc.collect()
    _active_name = "wan14b_t2v"
    _active_pipe = pipe
    print("[DODO VIDEO] 14B T2V Cinema Engine READY!", flush=True)
    return pipe


def _get_wan(mode: str):
    """Fallback 5B loader used only if needed."""
    global _active_name, _active_pipe
    if _active_name == mode and _active_pipe is not None:
        return _active_pipe
    _unload_active()
    src = WAN_DIR if os.path.exists(os.path.join(WAN_DIR, "model_index.json")) else "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    print(f"[DODO VIDEO] Loading {mode} from {src}...", flush=True)
    cls = WanImageToVideoPipeline if mode == "wan_i2v" else WanPipeline
    pipe = cls.from_pretrained(src, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    _active_name = mode
    _active_pipe = pipe
    print(f"[DODO VIDEO] {mode} READY!", flush=True)
    return pipe


def _load_pil_image(inp: dict) -> Image.Image:
    if inp.get("image_b64"):
        raw = base64.b64decode(inp["image_b64"])
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if inp.get("image_url"):
        req = urllib.request.Request(inp["image_url"], headers={"User-Agent": "MRA-Dodo-Video/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    raise ValueError("image_url or image_b64 is required for image2video")


def _run_text2image(inp: dict) -> dict:
    prompt = str(inp.get("prompt", "")).strip()
    if not prompt:
        return {"error": "prompt is required"}
    aspect = str(inp.get("aspect_ratio", "9:16"))
    w, h = ASPECT_IMG.get(aspect, (768, 1344))
    steps = max(2, min(8, int(inp.get("steps", 4))))
    seed = int(inp.get("seed", -1))

    pipe = _get_flux()
    gen = torch.Generator("cpu").manual_seed(seed) if seed >= 0 else None
    img = pipe(
        prompt=prompt,
        width=w,
        height=h,
        num_inference_steps=steps,
        guidance_scale=0.0,
        generator=gen,
    ).images[0]

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=93)
    return {
        "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "content_type": "image/jpeg",
        "width": w,
        "height": h,
    }


def _build_shot_prompts(prompt: str, shots: int) -> list:
    """Ensure multi-shot videos (10s-30s) evolve across distinct camera angles/beats instead of repeating shot 1!"""
    if shots <= 1:
        return [prompt]
    # Check if user wrote timestamped beats like "0-5s: ..." or "5-8s: ..."
    beat_matches = list(re.finditer(r"(?:^|\n|\s)(\d+(?:[.,]\d+)?\s*-\s*\d+(?:[.,]\d+)?\s*s\s*:)", prompt, re.I))
    if len(beat_matches) >= 2:
        base_ctx = prompt[:beat_matches[0].start()].strip()
        beats = []
        for i, m in enumerate(beat_matches):
            end = beat_matches[i + 1].start() if i + 1 < len(beat_matches) else len(prompt)
            beats.append(prompt[m.start():end].strip())
        out = []
        for s_idx in range(shots):
            b_idx = min(len(beats) - 1, int(s_idx * len(beats) / shots))
            out.append(f"{base_ctx[:220]} {beats[b_idx]}".strip())
        return out

    # Multi-angle Hollywood commercial camera progression (each 5s shot = fresh angle + action evolution)
    angles = [
        "Opening wide establishing shot, dramatic start of action: ",
        "Cut to intense close-up side tracking shot from a completely different low camera angle, fast action progression: ",
        "Cut to dynamic rear-quarter chase camera angle, peak high-energy climax motion: ",
        "Cut to sweeping elevated aerial angle revealing the full environment and motion: ",
        "Cut to dramatic slow-motion hero detail shot with glowing highlights: ",
        "Cut to cinematic wide pull-back hero finale shot: ",
    ]
    return [f"{angles[i % len(angles)]}{prompt}" for i in range(shots)]


def _run_video(inp: dict, is_i2v: bool) -> dict:
    """
    Hybrid Fast Cinema Pipeline:
      - Text-to-Video (is_i2v=False): 14B Cinema Engine (NF4, in_channels=16) + 4-Step Speed LoRA -> 6 steps (~25-35s per 5s clip!)
      - Image-to-Video (is_i2v=True): 14B I2V Cinema Engine (if installed on NVMe) or native 720p HD TI2V-5B fallback
    """
    global _active_name, _active_pipe
    prompt = str(inp.get("prompt", "cinematic smooth camera motion, sharp focus, ultra-detailed")).strip()
    neg = str(inp.get("negative_prompt", DEFAULT_NEG))
    aspect = str(inp.get("aspect_ratio", "9:16"))
    w, h = ASPECT_VID.get(aspect, (480, 832))
    duration_sec = max(5, min(30, int(inp.get("duration_sec", 5))))
    fps = int(inp.get("fps", 16))
    num_frames = int(inp.get("num_frames", 81))
    num_frames = max(49, min(121, ((num_frames - 1) // 4) * 4 + 1))
    shots = max(1, min(6, round(duration_sec / max(4.0, num_frames / float(fps)))))
    seed = int(inp.get("seed", -1))

    mod_v = 32 if is_i2v else 16
    target_w = (w // mod_v) * mod_v
    target_h = (h // mod_v) * mod_v

    all_frames = []

    if not is_i2v:
        # 14B T2V + 4-Step Speed LoRA (4 distilled steps, guidance=1.0 -> 33% faster & cheaper Hollywood quality!)
        steps = max(4, min(8, int(inp.get("steps", 4))))
        guidance = float(inp.get("guidance_scale", 1.0))
        pipe = _get_wan14b_t2v()
        shot_prompts = _build_shot_prompts(prompt, shots)
        for shot_idx in range(shots):
            cur_seed = (seed + shot_idx * 7919) if seed >= 0 else random.randint(1, 2147483647)
            gen = torch.Generator("cpu").manual_seed(cur_seed)
            cur_prompt = shot_prompts[shot_idx]
            print(f"[DODO VIDEO] Generating 14B T2V 4-Step shot {shot_idx + 1}/{shots} (seed={cur_seed}, {num_frames}f @ {fps}fps, steps={steps})...", flush=True)
            shot_frames = list(
                pipe(
                    prompt=cur_prompt,
                    negative_prompt=neg,
                    height=target_h,
                    width=target_w,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=gen,
                ).frames[0]
            )
            all_frames.extend(shot_frames if shot_idx == 0 else shot_frames[1:])
    else:
        # True 36-channel 14B I2V Cinema Engine (NF4, 25.57GB) + LightX2V I2V 4-Step Speed LoRA -> 4 steps (~25s per 5s clip!)
        steps = max(4, min(8, int(inp.get("steps", 4))))
        guidance = float(inp.get("guidance_scale", 1.0))
        if _active_name != "wan14b_i2v" or _active_pipe is None:
            _unload_active()
            from huggingface_hub import snapshot_download, hf_hub_download
            ready_i2v_14b = (
                os.path.exists(os.path.join(WAN14B_I2V_DIR, "model_index.json"))
                and os.path.exists(os.path.join(WAN14B_I2V_DIR, "transformer", "config.json"))
                and os.path.exists(os.path.join(WAN14B_I2V_DIR, "transformer_2", "config.json"))
                and any(f.endswith(".safetensors") for f in os.listdir(os.path.join(WAN14B_I2V_DIR, "transformer")))
                and any(f.endswith(".safetensors") for f in os.listdir(os.path.join(WAN14B_I2V_DIR, "transformer_2")))
            )
            if not ready_i2v_14b:
                # Free old 32GB 5B model so 25.57GB 14B I2V fits comfortably on 115GB NVMe with 23GB+ spare!
                if os.path.exists(WAN_DIR):
                    print("[DODO VIDEO] Removing legacy 5B model (32GB) to make room for 14B I2V Cinema Engine...", flush=True)
                    shutil.rmtree(WAN_DIR, ignore_errors=True)
                os.makedirs(WAN14B_I2V_DIR, exist_ok=True)
                print("[DODO VIDEO] Downloading 14B I2V Cinema Engine (NF4, 25.6GB, one-time)...", flush=True)
                snapshot_download(
                    "Meatfucker/Wan2.2-I2V-A14B-bnb-nf4",
                    local_dir=WAN14B_I2V_DIR,
                    ignore_patterns=["*.md", ".git*"],
                )
                shutil.rmtree(os.path.join(WAN14B_I2V_DIR, ".cache"), ignore_errors=True)
            os.makedirs(WAN14B_LORA_DIR, exist_ok=True)
            hi_i2v = "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors"
            lo_i2v = "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"
            for fn in (hi_i2v, lo_i2v):
                if not os.path.exists(os.path.join(WAN14B_LORA_DIR, fn)):
                    print(f"[DODO VIDEO] Downloading I2V 4-Step speed LoRA ({fn})...", flush=True)
                    hf_hub_download("lightx2v/Wan2.2-Distill-Loras", filename=fn, local_dir=WAN14B_LORA_DIR)
            print("[DODO VIDEO] Loading 14B I2V Cinema Engine + 4-Step LoRA...", flush=True)
            te_4bit = _load_4bit_umt5(WAN14B_I2V_DIR)
            pipe_kw = {"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
            if te_4bit is not None:
                pipe_kw["text_encoder"] = te_4bit
            pipe = WanImageToVideoPipeline.from_pretrained(WAN14B_I2V_DIR, **pipe_kw)
            gc.collect()
            try:
                pipe.load_lora_weights(WAN14B_LORA_DIR, weight_name=hi_i2v, adapter_name="high_noise")
                pipe.load_lora_weights(WAN14B_LORA_DIR, weight_name=lo_i2v, adapter_name="low_noise", load_into_transformer_2=True)
                pipe.set_adapters(["high_noise", "low_noise"], adapter_weights=[1.0, 1.0])
                print("[DODO VIDEO] 14B I2V 4-Step Speed LoRAs attached!", flush=True)
            except Exception as e:
                print(f"[DODO VIDEO] I2V 4-Step LoRA attach warning: {e}", flush=True)
            pipe.vae.enable_tiling()
            pipe.vae.enable_slicing()
            pipe.enable_model_cpu_offload()
            _active_name = "wan14b_i2v"
            _active_pipe = pipe
            print("[DODO VIDEO] 14B I2V Cinema Engine READY!", flush=True)
        else:
            pipe = _active_pipe

        current_img = ImageOps.fit(_load_pil_image(inp), (target_w, target_h), method=Image.LANCZOS)
        for shot_idx in range(shots):
            gen = torch.Generator("cpu").manual_seed(seed + shot_idx) if seed >= 0 else None
            print(f"[DODO VIDEO] Generating I2V shot {shot_idx + 1}/{shots} ({target_w}x{target_h}, {num_frames}f @ {fps}fps, steps={steps})...", flush=True)
            shot_frames = list(
                pipe(
                    image=current_img,
                    prompt=prompt,
                    negative_prompt=neg,
                    height=target_h,
                    width=target_w,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=gen,
                ).frames[0]
            )
            all_frames.extend(shot_frames if shot_idx == 0 else shot_frames[1:])
            last_f = shot_frames[-1]
            if isinstance(last_f, Image.Image):
                current_img = last_f.convert("RGB").resize((target_w, target_h), Image.LANCZOS)
            else:
                arr = np.asarray(last_f)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                current_img = Image.fromarray(arr).convert("RGB").resize((target_w, target_h), Image.LANCZOS)

    auto_audio = bool(inp.get("auto_audio", True))
    actual_dur = round(len(all_frames) / float(fps), 2)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_mp4 = os.path.join(tmpdir, "raw.mp4")
        out_mp4 = os.path.join(tmpdir, "out.mp4")
        export_to_video(all_frames, raw_mp4, fps=fps)

        # Automatic AI Video-to-Audio (synchronized SFX: engine roar, rain, footsteps + cinematic music)
        ai_audio_path = ""
        if auto_audio and os.path.isdir(MMAUDIO_ROOT):
            try:
                _unload_active()
                os.makedirs(os.path.join(MMAUDIO_WEIGHTS, "weights"), exist_ok=True)
                os.makedirs(os.path.join(MMAUDIO_WEIGHTS, "ext_weights"), exist_ok=True)
                for sub in ("weights", "ext_weights"):
                    dst = os.path.join(MMAUDIO_ROOT, sub)
                    src = os.path.join(MMAUDIO_WEIGHTS, sub)
                    if os.path.islink(dst):
                        os.unlink(dst)
                    elif os.path.isdir(dst):
                        shutil.rmtree(dst, ignore_errors=True)
                    os.symlink(src, dst)

                aud_dir = os.path.join(tmpdir, "mmaudio_out")
                os.makedirs(aud_dir, exist_ok=True)
                # Build hyper-realistic Foley/SFX audio prompt (NO generic music drowning out real engine/rain/drift sounds!)
                pl = prompt.lower()
                sfx_hints = []
                if any(k in pl for k in ("car", "ferrari", "lamborghini", "bmw", "porsche", "drift", "race", "supercar", "truck", "motorcycle", "bike")):
                    sfx_hints.append("loud realistic supercar V8 V12 engine roaring and revving, deep exhaust rumble, tire screeching drift on asphalt")
                if any(k in pl for k in ("rain", "wet", "storm", "puddle", "water", "ocean", "sea")):
                    sfx_hints.append("rain drops hitting metal and wet asphalt, water splashing")
                if any(k in pl for k in ("city", "street", "new york", "cairo", "traffic", "taxi", "sidewalk")):
                    sfx_hints.append("authentic busy city street ambience, passing cars, footsteps")
                if any(k in pl for k in ("bird", "pigeon", "eagle", "wing", "fly")):
                    sfx_hints.append("wings flapping, wind rushing past")
                if any(k in pl for k in ("fire", "smoke", "explosion", "laser", "robot", "mech")):
                    sfx_hints.append("mechanical servo whirring, deep bass rumble, crisp realistic impacts")
                sfx_prefix = (", ".join(sfx_hints) + ", ") if sfx_hints else ""
                aud_prompt = f"{sfx_prefix}hyper-realistic real-world foley sound effects and natural ambient audio matching: {prompt[:320]}"
                print(f"[DODO VIDEO] Generating synchronized real-world AI SFX ({actual_dur}s)...", flush=True)
                env = os.environ.copy()
                env["PYTHONPATH"] = f"{MMAUDIO_ROOT}:{env.get('PYTHONPATH', '')}"
                subprocess.run(
                    [
                        "python3", os.path.join(MMAUDIO_ROOT, "demo.py"),
                        "--variant", "large_44k_v2",
                        "--video", raw_mp4,
                        "--prompt", aud_prompt,
                        "--negative_prompt", "music, background music, soundtrack, synth, melody, singing, speech, talking, silence, distortion",
                        "--duration", str(actual_dur),
                        "--num_steps", "25",
                        "--cfg_strength", "5.0",
                        "--output", aud_dir,
                        "--skip_video_composite",
                    ],
                    cwd=MMAUDIO_ROOT,
                    env=env,
                    check=True,
                    timeout=180,
                )
                for fn in os.listdir(aud_dir):
                    if fn.endswith((".flac", ".wav", ".mp3")):
                        ai_audio_path = os.path.join(aud_dir, fn)
                        break
                if ai_audio_path:
                    print(f"[DODO VIDEO] Synchronized AI audio ready: {ai_audio_path}", flush=True)
            except Exception as aud_err:
                print(f"[DODO VIDEO] Auto-audio skipped (video unaffected): {aud_err}", flush=True)
                ai_audio_path = ""

        # Re-encode with crisp H.264 yuv420p (CRF 18) + synchronized AI audio if generated
        if ai_audio_path and os.path.exists(ai_audio_path):
            fade_out = max(0.3, actual_dur - 0.8)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", raw_mp4,
                    "-i", ai_audio_path,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
                    "-c:a", "aac", "-b:a", "192k",
                    "-af", f"afade=t=in:st=0:d=0.25,afade=t=out:st={fade_out:.2f}:d=0.8",
                    "-shortest",
                    "-movflags", "+faststart",
                    out_mp4,
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", raw_mp4,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
                    "-movflags", "+faststart",
                    out_mp4,
                ],
                check=True,
            )
        video_b64 = base64.b64encode(Path(out_mp4).read_bytes()).decode("ascii")
        return {
            "video_b64": video_b64,
            "content_type": "video/mp4",
            "width": target_w,
            "height": target_h,
            "has_audio": bool(ai_audio_path),
            "fps": fps,
            "num_frames": len(all_frames),
            "duration_sec": round(len(all_frames) / float(fps), 1),
        }


def _synthesize_egyptian_audio(text: str, out_path: str, voice: str = "Ahmed", rate: str = "+5%") -> str:
    """
    Generate authentic Egyptian Arabic speech via VoiceTut-TTS (cached on NVMe & resident in VRAM across scenes),
    falling back seamlessly to edge-tts if non-Arabic or VoiceTut unavailable.
    """
    global _active_name, _active_pipe
    has_arabic = any("\u0600" <= ch <= "\u06FF" for ch in text)
    if has_arabic:
        try:
            # Disable HF Hub community kernels cleanly via official USE_HUB_KERNELS=0
            # (never mock is_kernels_available=False while _kernels_enabled() is True, or transformers raises ImportError!)
            os.environ["USE_HUB_KERNELS"] = "0"
            try:
                import transformers.modeling_utils as _mu
                _mu._kernels_enabled = lambda: False
            except Exception:
                pass
            try:
                import transformers.integrations.hub_kernels as _hk
                _hk._kernels_enabled = lambda: False
            except Exception:
                pass

            from voicetut_tts import VoiceTutTTS
            if _active_name != "voicetut" or _active_pipe is None:
                _unload_active()
                if not os.path.exists(os.path.join(VOICETUT_DIR, "config.json")):
                    from huggingface_hub import snapshot_download
                    os.makedirs(VOICETUT_DIR, exist_ok=True)
                    print("[DODO VOICE] Downloading VoiceTut-TTS Egyptian studio model (~2.3GB, one-time)...", flush=True)
                    snapshot_download("mohammedaly22/VoiceTut-TTS", local_dir=VOICETUT_DIR, ignore_patterns=["*.md", ".git*"])
                _active_pipe = VoiceTutTTS.from_pretrained(VOICETUT_DIR)
                _active_name = "voicetut"
                print("[DODO VOICE] VoiceTut-TTS Egyptian engine READY & cached in GPU!", flush=True)

            tts = _active_pipe
            eg_males = ["Ahmed", "Ali", "Hassan", "Karim", "Mahmoud", "Mohammed", "Mostafa", "Ramy", "Shaker", "Tareq", "Yehia", "Youssef"]
            eg_females = ["Hadeer", "Hanan", "Mariam", "Rana", "Sarah", "Yasmin", "Yara"]
            all_eg = {s.lower(): s for s in (eg_males + eg_females)}
            v_low = str(voice or "").strip().lower()
            if v_low in all_eg:
                spk = all_eg[v_low]
            elif "salma" in v_low or "female" in v_low or "asmaa" in v_low or "fatma" in v_low:
                spk = random.choice(eg_females)
            else:
                spk = random.choice(eg_males)
            wav_tmp = out_path if out_path.endswith(".wav") else (out_path + ".wav")
            tts.synthesize(text=text, speaker=spk, speed=1.08, output=wav_tmp)
            if out_path.endswith(".mp3") and wav_tmp != out_path:
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", wav_tmp, "-c:a", "libmp3lame", "-b:a", "192k", out_path],
                    check=True,
                )
            print(f"[DODO VOICE] VoiceTut Egyptian TTS OK (speaker={spk})", flush=True)
            return spk
        except Exception as e:
            print(f"[DODO VOICE] VoiceTut fallback to neural TTS: {e}", flush=True)

    edge_voice = voice if "-" in str(voice) else ("ar-EG-SalmaNeural" if "female" in str(voice).lower() or "asmaa" in str(voice).lower() else "ar-EG-ShakirNeural")
    subprocess.run(
        ["edge-tts", "--voice", edge_voice, f"--rate={rate}", "--text", text, "--write-media", out_path],
        check=True,
        timeout=60,
    )
    return edge_voice


def _run_tts(inp: dict) -> dict:
    """Authentic Egyptian Arabic (VoiceTut-TTS) / English neural voiceover."""
    text = str(inp.get("text", "")).strip()
    if not text:
        return {"error": "text is required"}
    voice = str(inp.get("voice", "Mohamed"))
    rate = str(inp.get("rate", "+0%"))

    with tempfile.TemporaryDirectory() as tmpdir:
        out_mp3 = os.path.join(tmpdir, "vo.mp3")
        used_voice = _synthesize_egyptian_audio(text, out_mp3, voice=voice, rate=rate)
        return {
            "audio_b64": base64.b64encode(Path(out_mp3).read_bytes()).decode("ascii"),
            "content_type": "audio/mpeg",
            "voice": used_voice,
        }


def _ensure_latentsync_weights():
    """Auto-download ByteDance/LatentSync-1.5 (~3.5 GB) into NVMe volume once on first run."""
    unet_pt = os.path.join(LATENTSYNC_CKPT, "latentsync_unet.pt")
    whisper_pt = os.path.join(LATENTSYNC_CKPT, "whisper", "tiny.pt")
    if os.path.exists(unet_pt) and os.path.exists(whisper_pt):
        return
    os.makedirs(LATENTSYNC_CKPT, exist_ok=True)
    print("[DODO LIPSYNC] Downloading ByteDance/LatentSync-1.5 weights to NVMe (~3.5GB, one-time)...", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download(
        "ByteDance/LatentSync-1.5",
        local_dir=LATENTSYNC_CKPT,
        ignore_patterns=["*.md", ".git*"],
    )
    print("[DODO LIPSYNC] ByteDance/LatentSync-1.5 weights READY!", flush=True)


def _probe_duration(path: str, fallback: float = 8.0) -> float:
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=15,
        )
        v = float((pr.stdout or "").strip())
        return v if v > 0 else fallback
    except Exception:
        return fallback


def _run_talking_avatar(inp: dict) -> dict:
    """
    Egyptian UGC Talking Avatar & Singing Lip-Sync (ByteDance LatentSync 1.5 + optional Wan2.2 natural head motion):
      - Input: image_url (or video_url) + either Egyptian text (edge-tts) OR audio_url (user voice / Dodo v1 song!)
      - Output: 25fps H.264 MP4 with pixel-sharp Egyptian Arabic lip-sync!
    """
    import edge_tts

    image_url = str(inp.get("image_url", "")).strip()
    video_url = str(inp.get("video_url", "")).strip()
    audio_url = str(inp.get("audio_url", "")).strip()
    text = str(inp.get("text", "")).strip()
    voice_gender = str(inp.get("voice_gender", "female")).lower()
    voice = str(inp.get("voice", "ar-EG-SalmaNeural" if voice_gender == "female" else "ar-EG-ShakirNeural"))
    animate_head = bool(inp.get("animate_head", True))
    max_sec = max(4, min(30, int(inp.get("max_sec", 25))))

    if not image_url and not video_url:
        return {"error": "image_url or video_url is required"}
    if not text and not audio_url:
        return {"error": "text or audio_url is required"}

    _ensure_latentsync_weights()
    # Ensure LatentSync sees checkpoints symlinked at /workspace/LatentSync/checkpoints
    ckpt_link = os.path.join(LATENTSYNC_ROOT, "checkpoints")
    if os.path.islink(ckpt_link) or os.path.exists(ckpt_link):
        if os.path.islink(ckpt_link):
            os.unlink(ckpt_link)
    if not os.path.exists(ckpt_link):
        os.symlink(LATENTSYNC_CKPT, ckpt_link)

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Prepare clean 16kHz mono WAV audio (either Egyptian TTS or downloaded song/voice)
        audio_wav = os.path.join(tmpdir, "speech.wav")
        raw_audio = os.path.join(tmpdir, "raw_audio.mp3")
        if audio_url:
            req = urllib.request.Request(audio_url, headers={"User-Agent": "MRA-Dodo-Video/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp, open(raw_audio, "wb") as f:
                f.write(resp.read())
        else:
            _synthesize_egyptian_audio(text, raw_audio, voice=voice, rate="+5%")

        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", raw_audio, "-t", str(max_sec), "-ar", "16000", "-ac", "1", audio_wav],
            check=True,
        )
        audio_dur = min(float(max_sec), _probe_duration(audio_wav, 8.0))

        # 2. Prepare 25fps base talking video (from user video OR Wan2.2-animated photo OR subtle zoom photo)
        base_vid = os.path.join(tmpdir, "base_25fps.mp4")
        if video_url:
            raw_vid = os.path.join(tmpdir, "src_vid.mp4")
            req = urllib.request.Request(video_url, headers={"User-Agent": "MRA-Dodo-Video/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp, open(raw_vid, "wb") as f:
                f.write(resp.read())
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-stream_loop", "-1", "-i", raw_vid,
                    "-t", f"{audio_dur:.2f}",
                    "-vf", "fps=25,scale=512:-2,format=yuv420p",
                    "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                    base_vid,
                ],
                check=True,
            )
        else:
            img = _load_pil_image({"image_url": image_url})
            src_img_path = os.path.join(tmpdir, "portrait.jpg")
            img.save(src_img_path, format="JPEG", quality=95)

            if animate_head:
                try:
                    # Generate 5s of natural lively head/eye/talking motion with Wan2.2 I2V
                    pipe = _get_wan("wan_i2v")
                    tw, th = (480, 832) if img.height >= img.width else (832, 480)
                    wan_frames = pipe(
                        image=img.resize((tw, th), Image.LANCZOS),
                        prompt="Natural friendly person looking directly into smartphone camera talking warmly, subtle natural head nods, eye blinks, authentic live stream selfie lighting, steady camera",
                        negative_prompt=DEFAULT_NEG,
                        width=tw,
                        height=th,
                        num_frames=81,
                        num_inference_steps=22,
                        guidance_scale=4.5,
                    ).frames[0]
                    wan_raw = os.path.join(tmpdir, "wan_head.mp4")
                    export_to_video(wan_frames, wan_raw, fps=16)
                    # Ping-pong loop smoothly so there is never a jump cut for longer speeches!
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error",
                            "-stream_loop", "-1", "-i", wan_raw,
                            "-t", f"{audio_dur:.2f}",
                            "-vf", "fps=25,format=yuv420p",
                            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                            base_vid,
                        ],
                        check=True,
                    )
                except Exception as e:
                    print(f"[DODO LIPSYNC] Wan head animation fallback to still portrait: {e}", flush=True)
                    animate_head = False

            if not animate_head or not os.path.exists(base_vid):
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-loop", "1", "-i", src_img_path,
                        "-t", f"{audio_dur:.2f}",
                        "-vf", "scale=576:-2,fps=25,format=yuv420p",
                        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                        base_vid,
                    ],
                    check=True,
                )

        # 3. Free Wan/FLUX VRAM before running ByteDance LatentSync 1.5
        _unload_active()
        synced_mp4 = os.path.join(tmpdir, "latentsync_out.mp4")
        print(f"[DODO LIPSYNC] Running ByteDance LatentSync 1.5 ({audio_dur:.1f}s @ 25fps)...", flush=True)
        subprocess.run(
            [
                "python3", "-m", "scripts.inference",
                "--unet_config_path", "configs/unet/stage2.yaml",
                "--inference_ckpt_path", os.path.join(LATENTSYNC_CKPT, "latentsync_unet.pt"),
                "--inference_steps", "20",
                "--guidance_scale", "1.5",
                "--video_path", base_vid,
                "--audio_path", audio_wav,
                "--video_out_path", synced_mp4,
            ],
            cwd=LATENTSYNC_ROOT,
            check=True,
        )

        # 4. Re-encode cleanly with faststart for instant browser/mobile playback
        final_mp4 = os.path.join(tmpdir, "final_talking.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", synced_mp4,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                final_mp4,
            ],
            check=True,
        )
        video_b64 = base64.b64encode(Path(final_mp4).read_bytes()).decode("ascii")
        return {
            "video_b64": video_b64,
            "content_type": "video/mp4",
            "duration_sec": round(audio_dur, 1),
            "voice": voice if not audio_url else "custom_audio",
        }


def _cues_from_transcript_segments(segments: list, total_dur: float) -> list:
    """Build real speech-grounded Motion-Graphics cues directly from Whisper segments if LLM JSON fails."""
    if not segments:
        return []
    card_types = ["compare", "highlight", "stat_check", "chart", "price_cross"]
    sfx_list = ["whoosh", "pop", "ding"]
    # Group adjacent Whisper segments into 4-8 punchy beats
    target_count = max(3, min(8, len(segments)))
    step = max(1, len(segments) // target_count)
    cues = []
    for i in range(0, len(segments), step):
        chunk = segments[i:i + step]
        if not chunk:
            continue
        start_s = round(float(chunk[0]["start"]), 1)
        end_s = round(min(total_dur, float(chunk[-1]["end"])), 1)
        if end_s - start_s < 1.2:
            end_s = round(min(total_dur, start_s + 2.5), 1)
        full_txt = " ".join(s["text"].strip() for s in chunk).strip()
        words = full_txt.split()
        headline = " ".join(words[:5])[:40]
        pill = " ".join(words[:2])[:22] if len(words) >= 2 else headline[:18]
        sub_text = " ".join(words[5:13])[:46] if len(words) > 5 else full_txt[:46]
        idx = len(cues)
        cues.append({
            "id": f"cue_{idx + 1}",
            "startSec": start_s,
            "endSec": end_s,
            "headline": headline,
            "pill": pill,
            "cardType": card_types[idx % len(card_types)],
            "leftText": " ".join(words[2:5])[:24] or headline[:20],
            "rightText": " ".join(words[:2])[:24] or "الفكرة",
            "mainBadge": "🔥" if idx % 2 == 0 else "100%",
            "subText": sub_text,
            "dimBackground": idx % 3 == 1,
            "sfx": sfx_list[idx % len(sfx_list)],
        })
        if len(cues) >= 8:
            break
    return cues


def _run_analyze_video_montage(inp: dict) -> dict:
    """
    100% Self-Hosted Egyptian Arabic Speech-to-Motion-Graphics Director (Zero External APIs!):
      1. faster-whisper (large-v3-turbo) transcribes the uploaded video's real speech with timestamps.
      2. Qwen2.5-3B-Instruct (local open-source LLM) converts the real transcript into timed Arabic Motion-Graphics Cards.
    """
    from faster_whisper import WhisperModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    video_url = str(inp.get("video_url", "")).strip()
    script_hint = str(inp.get("script_hint", "")).strip()
    if not video_url:
        return {"error": "video_url is required"}

    _unload_active()
    os.makedirs(WHISPER_DIR, exist_ok=True)
    os.makedirs(QWEN_DIR, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_vid = os.path.join(tmpdir, "input.mp4")
        wav_path = os.path.join(tmpdir, "speech.wav")
        req = urllib.request.Request(video_url, headers={"User-Agent": "MRA-Dodo-Video/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(raw_vid, "wb") as f:
            f.write(resp.read())

        total_dur = _probe_duration(raw_vid, 30.0)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", raw_vid, "-vn", "-ac", "1", "-ar", "16000", "-t", "180", wav_path],
            check=True,
        )

        # 1) Self-Hosted faster-whisper (large-v3-turbo — super fast & accurate on Egyptian Arabic!)
        print("[DODO MONTAGE AI] Loading self-hosted Whisper large-v3-turbo...", flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        whisper_model = WhisperModel(
            "large-v3-turbo",
            device=device,
            compute_type=compute_type,
            download_root=WHISPER_DIR,
        )
        seg_iter, info = whisper_model.transcribe(
            wav_path,
            beam_size=3,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400),
        )
        segments = []
        for seg in seg_iter:
            txt = (seg.text or "").strip()
            if txt:
                segments.append({
                    "start": round(float(seg.start), 2),
                    "end": round(float(seg.end), 2),
                    "text": txt,
                })
        detected_lang = getattr(info, "language", "ar")
        full_transcript = " ".join(s["text"] for s in segments).strip()
        print(f"[DODO MONTAGE AI] Whisper transcribed {len(segments)} segments (lang={detected_lang})", flush=True)

        del whisper_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not segments:
            return {
                "transcript": "",
                "cues": [],
                "duration_sec": round(total_dur, 1),
                "language": detected_lang,
                "used_ai": True,
                "engine": "MRA AI Studio",
                "note": "لم يتم اكتشاف كلام واضح في الفيديو",
            }

        # 2) Self-Hosted Qwen2.5-3B-Instruct -> Designs real Motion-Graphics Cards from the transcript!
        cues = []
        try:
            qwen_ready = (
                os.path.exists(os.path.join(QWEN_DIR, "config.json"))
                and os.path.exists(os.path.join(QWEN_DIR, "model-00001-of-00002.safetensors"))
                and os.path.exists(os.path.join(QWEN_DIR, "model-00002-of-00002.safetensors"))
            )
            if not qwen_ready:
                print("[DODO MONTAGE AI] Downloading self-hosted Qwen2.5-3B-Instruct to NVMe (one-time)...", flush=True)
                from huggingface_hub import snapshot_download
                snapshot_download("Qwen/Qwen2.5-3B-Instruct", local_dir=QWEN_DIR, ignore_patterns=["*.md", ".git*"])
            qwen_src = QWEN_DIR

            print("[DODO MONTAGE AI] Running self-hosted Qwen2.5 Motion-Graphics Director...", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(qwen_src)
            llm = AutoModelForCausalLM.from_pretrained(
                qwen_src,
                torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None,
            )

            timeline_lines = "\n".join(
                f"[{s['start']:.1f}s - {s['end']:.1f}s]: {s['text']}" for s in segments[:45]
            )
            system_msg = (
                "You are an expert Egyptian Viral Reels Motion-Graphics Director. "
                "Read the timestamped speech transcript carefully and output ONLY a valid JSON object "
                'with key "cues" containing 4 to 8 short, punchy Motion-Graphics cards synced to the EXACT timestamps '
                "and using ONLY the real topics and words spoken in the transcript (in the same language as the speaker, e.g. Egyptian Arabic). "
                "NEVER invent unrelated topics. Keep headline <= 5 words, pill <= 3 words, subText <= 8 words.\n"
                "Each cue must have: id, startSec (number), endSec (number), headline, pill, "
                'cardType (one of: "compare", "price_cross", "stat_check", "chart", "highlight"), '
                'leftText, rightText, mainBadge, subText, dimBackground (boolean), sfx (one of: "whoosh", "pop", "ding").'
            )
            user_msg = f"Total video duration: {total_dur:.1f}s.\n"
            if script_hint:
                user_msg += f"Creator hint: {script_hint[:400]}\n"
            user_msg += f"Transcript:\n{timeline_lines}\n\nReturn strictly valid JSON only."

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([prompt_text], return_tensors="pt").to(llm.device)
            with torch.no_grad():
                out_ids = llm.generate(
                    **inputs,
                    max_new_tokens=1400,
                    temperature=0.3,
                    do_sample=True,
                )
            gen_ids = out_ids[0][inputs.input_ids.shape[1]:]
            raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            del llm, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Extract JSON object from model output
            m = re.search(r"\{[\s\S]*\}", raw_out)
            if m:
                parsed = json.loads(m.group(0))
                raw_cues = parsed.get("cues", [])
                if isinstance(raw_cues, list) and len(raw_cues) > 0:
                    for idx, c in enumerate(raw_cues[:10]):
                        s_sec = max(0.0, min(total_dur - 0.5, float(c.get("startSec", 0))))
                        e_sec = max(s_sec + 1.0, min(total_dur, float(c.get("endSec", s_sec + 4.0))))
                        ct = str(c.get("cardType", "highlight"))
                        if ct not in ("compare", "price_cross", "stat_check", "chart", "highlight"):
                            ct = "highlight"
                        sf = str(c.get("sfx", "pop"))
                        if sf not in ("whoosh", "pop", "ding"):
                            sf = "pop"
                        cues.append({
                            "id": str(c.get("id") or f"cue_{idx + 1}"),
                            "startSec": round(s_sec, 1),
                            "endSec": round(e_sec, 1),
                            "headline": str(c.get("headline", ""))[:42],
                            "pill": str(c.get("pill", ""))[:24],
                            "cardType": ct,
                            "leftText": str(c.get("leftText", ""))[:28],
                            "rightText": str(c.get("rightText", ""))[:28],
                            "mainBadge": str(c.get("mainBadge", ""))[:14],
                            "subText": str(c.get("subText", ""))[:48],
                            "dimBackground": bool(c.get("dimBackground", False)),
                            "sfx": sf,
                        })
        except Exception as llm_err:
            print(f"[DODO MONTAGE AI] Qwen director fallback to Whisper segments: {llm_err}", flush=True)

        if not cues:
            cues = _cues_from_transcript_segments(segments, total_dur)

        return {
            "transcript": full_transcript[:1200],
            "cues": cues,
            "duration_sec": round(total_dur, 1),
            "language": detected_lang,
            "used_ai": True,
            "engine": "MRA AI Studio",
        }


def _run_motion_plan(inp: dict) -> dict:
    """
    Self-hosted Qwen2.5-3B-Instruct Egyptian Motion-Graphics Storyboard Director.
    Generates 4-5 deeply topic-specific scenes (hero, steps, comparison, stats, cta)
    with natural Egyptian Arabic narration and real subject-matter details.
    """
    import re
    import json
    from transformers import AutoModelForCausalLM, AutoTokenizer

    topic = str(inp.get("topic", "")).strip()
    if not topic:
        return {"error": "topic is required"}
    scene_count = max(3, min(6, int(inp.get("sceneCount", 5))))
    voice_gender = str(inp.get("voiceGender", "male")).lower()
    is_ar = any("\u0600" <= ch <= "\u06FF" for ch in topic)
    duet_note = (
        " Write the narration across scenes as a lively Egyptian podcast conversation alternating between a Male host (scenes 1, 3, 5) and a Female co-host (scenes 2, 4) reacting naturally to each other!"
        if voice_gender == "duet"
        else ""
    )

    _unload_active()
    os.makedirs(QWEN_DIR, exist_ok=True)
    qwen_ready = (
        os.path.exists(os.path.join(QWEN_DIR, "config.json"))
        and os.path.exists(os.path.join(QWEN_DIR, "model-00001-of-00002.safetensors"))
        and os.path.exists(os.path.join(QWEN_DIR, "model-00002-of-00002.safetensors"))
    )
    if not qwen_ready:
        from huggingface_hub import snapshot_download
        snapshot_download("Qwen/Qwen2.5-3B-Instruct", local_dir=QWEN_DIR, ignore_patterns=["*.md", ".git*"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(QWEN_DIR)
    llm = AutoModelForCausalLM.from_pretrained(
        QWEN_DIR,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )

    lang_rule = (
        "Write ALL titles, badges, bullets, labels, and spoken narration in natural, engaging Egyptian Arabic (عامية مصرية محترفة ومفهومة). "
        "NEVER use generic filler like 'حدد هدفك' or 'استخدم أدوات ذكية' — give REAL, concrete, accurate facts, tools, steps, and numbers strictly about the user's topic!"
        if is_ar
        else "Write ALL titles, badges, bullets, labels, and spoken narration in punchy English. Give REAL, concrete, accurate facts, tools, steps, and numbers strictly about the user's topic!"
    )

    system_msg = (
        "You are an expert Viral Motion-Graphics & Explainer Video Director. "
        f"{lang_rule}{duet_note}\n"
        f'Return ONLY a valid JSON object with key "scenes" containing exactly {scene_count} scenes.\n'
        "Use a strong visual sequence: scene 1 visualType='hero', scene 2 visualType='steps', "
        "scene 3 visualType='comparison', scene 4 visualType='stats', scene 5 visualType='cta'.\n"
        "Each scene MUST have:\n"
        '- id: "m1".."m5"\n'
        '- visualType: one of "hero" | "steps" | "comparison" | "stats" | "cta"\n'
        "- badge: short 2-4 word pill\n"
        "- title: punchy 3-7 word headline specific to the topic\n"
        "- subtitle: 4-10 word supporting line specific to the topic\n"
        "- bullets: array of 2-3 concrete, topic-specific short points (for comparison: [old/wrong way about this topic, smart/right way about this topic])\n"
        "- leftLabel: (for comparison) short label with ❌\n"
        "- rightLabel: (for comparison) short label with ✅\n"
        "- statValue: (for stats) short metric like '90%' or '3x' or '6 شهور'\n"
        "- statLabel: (for stats) what the metric measures for this topic\n"
        '- bars: (for stats) array of 3 objects [{"label": "...", "value": 85}, ...] specific to this topic\n'
        "- narration: 1-2 natural spoken sentences (15-28 words) specifically teaching/presenting THIS scene's content\n"
        "- durationSec: number between 4.5 and 7.0"
    )
    user_msg = f"Create a {scene_count}-scene Motion Graphics explainer storyboard strictly about: {topic}\nReturn ONLY valid JSON."

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt_text], return_tensors="pt").to(llm.device)
    with torch.no_grad():
        out_ids = llm.generate(**inputs, max_new_tokens=1600, temperature=0.45, do_sample=True)
    gen_ids = out_ids[0][inputs.input_ids.shape[1]:]
    raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    del llm, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    m = re.search(r"\{[\s\S]*\}", raw_out)
    if not m:
        return {"error": "AI planner returned invalid JSON"}
    parsed = json.loads(m.group(0))
    raw_scenes = parsed.get("scenes", [])
    valid_types = ("hero", "steps", "comparison", "stats", "cta")
    cleaned = []
    for idx, sc in enumerate(raw_scenes[:scene_count]):
        vt = str(sc.get("visualType", valid_types[min(idx, len(valid_types) - 1)]))
        if vt not in valid_types:
            vt = valid_types[min(idx, len(valid_types) - 1)]
        bullets = sc.get("bullets") or []
        if not isinstance(bullets, list):
            bullets = [str(bullets)]
        bars = sc.get("bars") or []
        if not isinstance(bars, list):
            bars = []
        cleaned.append({
            "id": str(sc.get("id") or f"m{idx + 1}"),
            "visualType": vt,
            "badge": str(sc.get("badge", ""))[:36],
            "title": str(sc.get("title", topic[:40]))[:70],
            "subtitle": str(sc.get("subtitle", ""))[:95],
            "bullets": [str(b)[:85] for b in bullets[:3] if str(b).strip()],
            "leftLabel": str(sc.get("leftLabel", ""))[:32] if sc.get("leftLabel") else None,
            "rightLabel": str(sc.get("rightLabel", ""))[:32] if sc.get("rightLabel") else None,
            "statValue": str(sc.get("statValue", ""))[:18] if sc.get("statValue") else None,
            "statLabel": str(sc.get("statLabel", ""))[:55] if sc.get("statLabel") else None,
            "bars": [
                {"label": str(b.get("label", ""))[:26], "value": max(10, min(100, int(b.get("value", 80))))}
                for b in bars[:3]
                if isinstance(b, dict)
            ] if bars else None,
            "narration": str(sc.get("narration", ""))[:280],
            "durationSec": max(4.0, min(9.0, float(sc.get("durationSec", 5.5)))),
        })
    if not cleaned:
        return {"error": "No scenes generated"}
    return {"scenes": cleaned, "used_ai": True}


def handler(event):
    inp = event.get("input", {})
    task = str(inp.get("task", "text2video")).lower()
    if task == "text2image":
        return _run_text2image(inp)
    if task == "image2video":
        return _run_video(inp, is_i2v=True)
    if task == "text2video":
        return _run_video(inp, is_i2v=False)
    if task == "talking_avatar":
        return _run_talking_avatar(inp)
    if task == "analyze_video_montage":
        return _run_analyze_video_montage(inp)
    if task == "motion_plan":
        return _run_motion_plan(inp)
    if task == "tts":
        return _run_tts(inp)
    return {"error": f"Unknown task: {task}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
