import asyncio
import base64
import gc
import io
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import runpod
import torch
from PIL import Image
from diffusers import FluxPipeline, WanImageToVideoPipeline, WanPipeline
from diffusers.utils import export_to_video

VOL_ROOT = "/runpod-volume/dodo-video"
FLUX_DIR = f"{VOL_ROOT}/FLUX.1-schnell"
WAN_DIR = f"{VOL_ROOT}/Wan2.2-TI2V-5B-Diffusers"
LATENTSYNC_ROOT = "/workspace/LatentSync"
LATENTSYNC_CKPT = f"{VOL_ROOT}/LatentSync-1.5"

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

DEFAULT_NEG = (
    "worst quality, low quality, blurry, distorted, deformed, watermark, text, "
    "subtitle, static, overexposed, lowres, ugly, artifacts"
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
    print(f"[DODO VIDEO] Loading FLUX.1-schnell from {src}...", flush=True)
    pipe = FluxPipeline.from_pretrained(src, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    _active_name = "flux"
    _active_pipe = pipe
    print("[DODO VIDEO] FLUX.1-schnell READY!", flush=True)
    return pipe


def _get_wan(mode: str):
    """mode: 'wan_t2v' or 'wan_i2v' (both load from the single unified Wan2.2-TI2V-5B checkpoint)."""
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


def _run_video(inp: dict, is_i2v: bool) -> dict:
    prompt = str(inp.get("prompt", "cinematic smooth camera motion, high detail")).strip()
    neg = str(inp.get("negative_prompt", DEFAULT_NEG))
    aspect = str(inp.get("aspect_ratio", "9:16"))
    w, h = ASPECT_VID.get(aspect, (480, 832))
    # 81 frames @ 16fps = 5.06s per seamless shot; chain multiple shots via last_frame for 10s / 15s / 30s!
    duration_sec = max(5, min(30, int(inp.get("duration_sec", 10))))
    fps = int(inp.get("fps", 16))
    num_frames = int(inp.get("num_frames", 81))
    num_frames = max(25, min(121, ((num_frames - 1) // 4) * 4 + 1))
    shots = max(1, min(6, round(duration_sec / max(3.0, num_frames / float(fps)))))
    steps = max(15, min(50, int(inp.get("steps", 28))))
    guidance = float(inp.get("guidance_scale", 5.0))
    seed = int(inp.get("seed", -1))

    mod_v = 32
    target_w = (w // mod_v) * mod_v
    target_h = (h // mod_v) * mod_v

    all_frames = []
    current_img = _load_pil_image(inp).resize((target_w, target_h), Image.LANCZOS) if is_i2v else None

    for shot_idx in range(shots):
        use_i2v = is_i2v or (shot_idx > 0 and current_img is not None)
        pipe = _get_wan("wan_i2v" if use_i2v else "wan_t2v")
        gen = torch.Generator("cpu").manual_seed(seed + shot_idx) if seed >= 0 else None

        kwargs = dict(
            prompt=prompt,
            negative_prompt=neg,
            height=target_h,
            width=target_w,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        )
        if use_i2v and current_img is not None:
            kwargs["image"] = current_img

        print(f"[DODO VIDEO] Generating shot {shot_idx + 1}/{shots} ({num_frames}f @ {fps}fps, i2v={use_i2v})...", flush=True)
        shot_frames = list(pipe(**kwargs).frames[0])
        if shot_idx == 0:
            all_frames.extend(shot_frames)
        else:
            # Drop the 1 overlapping anchor frame for seamless continuous motion
            all_frames.extend(shot_frames[1:])

        # Extract exact last frame as anchor image for the next 5-second continuation
        last_f = shot_frames[-1]
        if isinstance(last_f, Image.Image):
            current_img = last_f.convert("RGB").resize((target_w, target_h), Image.LANCZOS)
        else:
            arr = np.asarray(last_f)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            current_img = Image.fromarray(arr).convert("RGB").resize((target_w, target_h), Image.LANCZOS)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_mp4 = os.path.join(tmpdir, "raw.mp4")
        out_mp4 = os.path.join(tmpdir, "out.mp4")
        export_to_video(all_frames, raw_mp4, fps=fps)
        # Re-encode with H.264 yuv420p for 100% browser/mobile compatibility & compact size
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", raw_mp4,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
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
            "fps": fps,
            "num_frames": len(all_frames),
            "duration_sec": round(len(all_frames) / float(fps), 1),
        }


def _run_tts(inp: dict) -> dict:
    """Fast Egyptian Arabic / English neural voiceover via edge-tts."""
    import edge_tts

    text = str(inp.get("text", "")).strip()
    if not text:
        return {"error": "text is required"}
    voice = str(inp.get("voice", "ar-EG-ShakirNeural"))
    rate = str(inp.get("rate", "+0%"))

    with tempfile.TemporaryDirectory() as tmpdir:
        out_mp3 = os.path.join(tmpdir, "vo.mp3")
        async def _synth():
            comm = edge_tts.Communicate(text, voice=voice, rate=rate)
            await comm.save(out_mp3)
        asyncio.run(_synth())
        return {
            "audio_b64": base64.b64encode(Path(out_mp3).read_bytes()).decode("ascii"),
            "content_type": "audio/mpeg",
            "voice": voice,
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
            async def _synth():
                comm = edge_tts.Communicate(text, voice=voice, rate="+5%")
                await comm.save(raw_audio)
            asyncio.run(_synth())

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
    if task == "tts":
        return _run_tts(inp)
    return {"error": f"Unknown task: {task}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
