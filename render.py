"""GPU worker. Runs inside the ai-toolkit folder: python render.py jobs.json

{"models": "/data/models", "out": "/data/renders/x", "jobs": [{"name": "01", "scene": "scene.mp4", "characters": ["hero.png"],
  "prompt": "Swap ...", "loras": [["swap_v15", 1.0]], "seed": 7}]}

A scene is one shot: 24 fps, no audio, 17n+5 frames (22, 39, 56, 73, 90, 107, 124).
A finished shot is skipped on restart if its inputs, prompt and LoRAs have not changed.
"""
import functools
import hashlib
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402,F401  (ai-toolkit: sets up the environment, must come before torch)
import torch  # noqa: E402
from extensions_built_in.diffusion_models.minimax_h3 import minimax_h3 as h3  # noqa: E402
from extensions_built_in.inference_engine.engine import Engine, GenerationJob  # noqa: E402

import models  # noqa: E402

h3.ORIGINAL_REPO = os.environ.get("TOKENIZER_DIR", h3.ORIGINAL_REPO)
STEPS = 8


def sigmas(n, shift=6.0):
    """The 768p turbo LoRA expects shift 6; ai-toolkit defaults to 12."""
    return [shift * q / (1 + (shift - 1) * q) for q in ((n - i) / n for i in range(n))]


def output_size(w, h, side=768):
    """Native H3 size: short side 768, area up to 768x1344, both sides divisible by 32."""
    k = min(side / min(w, h), math.sqrt(side * side * 1.75 / (w * h)))
    return [max(32, round(x * k / 32) * 32) for x in (w, h)]


def save_video(gen, image, count=0, max_count=0, **_):
    """Replaces the stock writer: near-lossless, with correct BT.709 tags."""
    p, v = gen.get_image_path(count, max_count), image["video"]
    v = v.cpu().numpy() if hasattr(v, "cpu") else v
    if v.dtype != "uint8" or v.ndim != 4 or v.shape[-1] != 3:
        raise RuntimeError(f"unexpected frames: {v.dtype} {v.shape}")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{v.shape[2]}x{v.shape[1]}",
                    "-r", str(int(image["fps"])), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "8", "-colorspace", "bt709", "-color_primaries", "bt709",
                    "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", p], input=v.tobytes(), check=True)


@functools.cache
def sha256(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(loras, inputs):
    files = [sha256(x["path"]) for x in loras] + [sha256(v) for k, v in sorted(inputs.items()) if k.startswith("ctrl_img")]
    rest = [x["strength"] for x in loras] + [[k, v] for k, v in sorted(inputs.items()) if not k.startswith("ctrl_img")]
    return hashlib.sha256(json.dumps([files, rest]).encode()).hexdigest()


def scene_info(p):
    o = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_read_packets,color_space", "-of", "json", p],
                       capture_output=True, text=True, check=True).stdout
    s = json.loads(o)["streams"][0]
    n = int(s["nb_read_packets"])
    if s["r_frame_rate"] != "24/1" or n < 22 or (n - 5) % 17 or s.get("color_space") == "bt709":
        raise RuntimeError(f"scene is not prepared: {p}: {s}")
    return int(s["width"]), int(s["height"]), n


def main(jobs_file):
    with open(jobs_file) as f:
        batch = json.load(f)
    root, out, failed = batch["models"], batch["out"], []
    os.makedirs(out, exist_ok=True)
    h3.new_save_image_function = save_video
    engine = Engine(device="cuda", output_folder=f"/tmp/work/{os.path.basename(out)}", dtype="bf16")
    for job in batch["jobs"]:
        result = f"{out}/{job['name']}.mp4"
        w0, h0, frames = scene_info(job["scene"])
        w, h = output_size(w0, h0)
        loras = [{"path": x if "/" in x else models.path(root, x), "strength": s} for x, s in [*job["loras"], ["turbo", 1.0]]]
        inputs = {"width": w, "height": h, "num_frames": frames, "fps": 24, "guidance_scale": 1.0, "seed": job["seed"],
                  "prompt": job["prompt"], "num_inference_steps": STEPS, "sigmas": sigmas(STEPS)}
        for i, x in enumerate([*job["characters"], job["scene"]]):  # characters first, scene last, as in training
            inputs["ctrl_img" + (f"_{i}" if i else "")] = os.path.abspath(x)
        mark, mark_file = fingerprint(loras, inputs), f"{result}.sha"
        if os.path.exists(result) and os.path.exists(mark_file) and open(mark_file).read() == mark:
            print("already done:", job["name"], flush=True)
            continue
        t = time.time()
        g = GenerationJob({**models.model_config(root), "loras": loras}, inputs, {"latents": "none"})
        with torch.no_grad():
            engine._run(g)
        if g.error or not g.results:
            failed.append(job["name"])
            print("FAILED", job["name"], g.error, flush=True)
            continue
        active = engine.lora_stack.loras if engine.lora_stack else []
        if [(x.path, x.strength) for x in active] != [(x["path"], float(x["strength"])) for x in loras] or any(x.unmatched for x in active):
            raise RuntimeError("the wrong LoRAs are loaded")
        subprocess.run(["mv", g.results[0]["path"], result], check=True)
        with open(mark_file, "w") as f:
            f.write(mark)
        print("done", json.dumps({"name": job["name"], "seconds": round(time.time() - t, 1), "size": [w, h, frames],
                                  "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}), flush=True)
    if failed:
        raise SystemExit("not rendered: " + ", ".join(failed))


if __name__ == "__main__":
    main(sys.argv[1])
