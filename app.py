"""Kento Ai on Modal: swap characters in short animated clips.

modal run app.py::download                        once: model files to the volume, about 50 GB, no GPU
modal run app.py::swap --folder my_clip --dry   check the shot list, no GPU
modal run app.py::swap --folder my_clip           render every shot in my_clip/shots.json

Custom LoRA:
modal volume put kento-ai my_lora.safetensors /loras/my_lora.safetensors
modal run app.py::swap --folder my_clip --lora my_lora
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import modal

import models

HERE = Path(__file__).parent
DATA, AITK, CODE = "/data", "/ait", "/app"
MODELS = f"{DATA}/models"
# The MiniMax H3 license does not cover the US, EU, UK and South Korea, so everything runs elsewhere.
REGION = ["ca", "jp", "au", "in"]

app = modal.App("kento-ai")
volume = modal.Volume.from_name("kento-ai", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .run_commands(f"git clone https://github.com/ostris/ai-toolkit {AITK} && cd {AITK} && git checkout {models.AI_TOOLKIT}")
    .uv_pip_install(requirements=[str(HERE / "requirements.txt")], extra_index_url="https://download.pytorch.org/whl/cu130",
                    extra_options="--index-strategy unsafe-best-match")
    .env({"PYTHONPATH": CODE, "TOKENIZER_DIR": f"{MODELS}/tokenizer", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "models.py", f"{CODE}/models.py")
    .add_local_file(HERE / "render.py", f"{CODE}/render.py")
)


@app.function(image=image, volumes={DATA: volume}, region=REGION, timeout=2 * 3600, cpu=4, memory=8192)
def download():
    from huggingface_hub import hf_hub_download, snapshot_download

    for name, (repo, revision, file, size) in models.FILES.items():
        p = Path(models.path(MODELS, name))
        if not p.exists() or not models.is_complete(p, size):
            hf_hub_download(repo, file, revision=revision, local_dir=MODELS)
        if not models.is_complete(p, size):
            raise RuntimeError(f"{name}: incomplete download")
        if name in models.SHA256:
            with open(p, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != models.SHA256[name]:
                    raise RuntimeError(f"{name}: the file was changed upstream")
        print(f"{name}: {p.stat().st_size / 1e9:.2f} GB", flush=True)
    snapshot_download(models.TOKENIZER[0], revision=models.TOKENIZER[1], local_dir=f"{MODELS}/tokenizer",
                      allow_patterns=["FL2VA/tokenizer/*", "FL2VA/processor/*", "FL2VA/text_encoder/config.json"])
    volume.commit()


@app.function(image=image, volumes={DATA: volume}, region=REGION, gpu="RTX-PRO-6000", cpu=4, memory=40 * 1024,
              timeout=40 * 60, retries=0, max_containers=4, scaledown_window=2)
def render(clip: str, jobs: list[dict]):
    """One container loads the model once and renders its share of the shots."""
    import os

    volume.reload()
    Path("/tmp/jobs.json").write_text(json.dumps({"models": MODELS, "out": f"{DATA}/renders/{clip}", "jobs": jobs}))
    try:
        # Offline: a missing file becomes an error, not a silent download on a paid GPU.
        subprocess.run(["python", f"{CODE}/render.py", "/tmp/jobs.json"], cwd=AITK, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    finally:
        volume.commit()
    return [j["name"] for j in jobs]


def remote_name(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] + p.suffix.lower()


def read_shots(folder, lora, seed):
    """shots.json -> (jobs for the worker, {name on the volume: local file})."""
    jobs, files = [], {}
    clip = hashlib.sha256(str(folder).encode()).hexdigest()[:8]
    for s in json.loads((folder / "shots.json").read_text())["shots"]:
        people = s["characters"]
        local = [folder / c["image"] for c in people] + [folder / s["scene"]]
        missing = [str(f) for f in local if not f.is_file()]
        if missing:
            raise SystemExit(f"shot {s['id']}: no such file: {', '.join(missing)}")
        if not 1 <= len(people) <= 3 or not all(c["replaces"].strip() for c in people):
            raise SystemExit(f"shot {s['id']}: needs 1 to 3 characters, each with an image and a description of who it replaces")
        remote = [remote_name(f) for f in local]
        files.update(zip(remote, local))
        remote = [f"{DATA}/inputs/{clip}/{r}" for r in remote]
        jobs.append({"name": f"{s['id']:02d}", "scene": remote[-1], "characters": remote[:-1], "seed": s.get("seed", seed),
                     "prompt": models.prompt([c["replaces"].strip() for c in people], s.get("text")),
                     "loras": [[f"{DATA}/loras/{lora}.safetensors" if lora else "swap_v15", 1.0]]})
    if not jobs:
        raise SystemExit("shots.json has no shots")
    return clip, jobs, files


@app.local_entrypoint()
def swap(folder: str, lora: str = "", seed: int = 7, containers: int = 1, dry: bool = False):
    src = Path(folder).expanduser().resolve()
    clip, jobs, files = read_shots(src, lora, seed)
    for j in jobs:
        print(f"shot {j['name']}: {j['prompt']}")
    if dry:
        return print(f"{len(jobs)} shots are ready, nothing was started")
    with volume.batch_upload(force=True) as b:
        for name, f in files.items():
            b.put_file(f, f"/inputs/{clip}/{name}")
    t = time.time()
    batches = [x for x in (jobs[i::containers] for i in range(containers)) if x]
    (src / "output").mkdir(exist_ok=True)
    for names in render.starmap([(clip, b) for b in batches]):
        for n in names:
            (src / "output" / f"{n}.mp4").write_bytes(b"".join(volume.read_file(f"/renders/{clip}/{n}.mp4")))
            print(src / "output" / f"{n}.mp4")
    print(f"{len(jobs)} shots in {time.time() - t:.0f} s")
