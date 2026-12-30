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


def handler(event):
    inp = event.get("input", {})
    task = str(inp.get("task", "text2video")).lower()
    if task == "text2image":
        return _run_text2image(inp)
    if task == "image2video":
        return _run_video(inp, is_i2v=True)
    if task == "text2video":
        return _run_video(inp, is_i2v=False)
    if task == "tts":
        return _run_tts(inp)
    return {"error": f"Unknown task: {task}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
