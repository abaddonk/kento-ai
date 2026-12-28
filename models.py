"""Pinned model files, prompt format and model config. Shared by the Modal app and the GPU worker."""
import json
from pathlib import Path

AI_TOOLKIT = "0365b2d59267295242b0436475ca6d8a784c185c"  # ostris/ai-toolkit commit
_COMFY = ("Comfy-Org/MiniMax-H3", "1c41cfca8ebba91d0af792a05c5761fb2c3a7975")

# name: (repo, revision, file, expected size in bytes)
FILES = {
    "dit": (*_COMFY, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616),
    "text_encoder": (*_COMFY, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", None),
    "video_vae": (*_COMFY, "vae/minimax_h3_video_vae_fp16.safetensors", 5207808496),
    "audio_vae": (*_COMFY, "vae/minimax_h3_audio_vae_fp32.safetensors", 605254808),
    # Public character-swap LoRA. Used when no custom LoRA is given.
    "swap_v15": ("akatz-ai/MiniMax-H3-Character-Swap-LoRA", "main", "h3_character_swap_v1.5.safetensors", 155110792),
    # 8 steps instead of 28.
    "turbo": ("lightx2v/Minimax-h3-Turbo", "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
              "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", 1956193000),
}
# This repo is not pinned to a commit, so the content is checked instead.
SHA256 = {"swap_v15": "8f2c3c3eba161df8d0c6099598b4730f641f5ce01e04cd16d2427cff8a35218f"}
TOKENIZER = ("MiniMaxAI/MiniMax-H3", "12253298adb81e36757eabebb81d2ba1c0cc70cc")


def path(root, name):
    return f"{root}/{FILES[name][2]}"


def prompt(replaces, text=None):
    """Same wording as in the training pairs.

    replaces: who to swap, in the order of the character images.
    text: "keep", "remove" or None, for on-screen text.
    """
    parts = [f"{who}{' in <Video 1>' if i == 0 else ''} with the character in <Picture {i + 1}>" for i, who in enumerate(replaces)]
    s = "Swap " + (parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]) + "."
    s += " Keep the cuts, timing, camera movement, lighting and background of <Video 1>."
    return s + {"keep": " Keep the on-screen text.", "remove": " Remove the on-screen text.", None: ""}[text]


def is_complete(file, size=None):
    """Compare a safetensors file with its own header to catch partial downloads."""
    n = Path(file).stat().st_size
    with open(file, "rb") as f:
        k = int.from_bytes(f.read(8), "little")
        if n < 8 + k:
            return False
        header = json.loads(f.read(k))
    end = max(v["data_offsets"][1] for name, v in header.items() if name != "__metadata__")
    return n == 8 + k + end and size in (None, n)


def model_config(root):
    return {
        "name_or_path": "Comfy-Org/MiniMax-H3", "arch": "minimax_h3_ref2va",
        "quantize": True, "qtype": "convrot8", "quantize_te": True, "qtype_te": "nvfp4", "low_vram": False,
        "model_kwargs": {
            "image_refs_as_video": False, "image_ref_video_frames": 5, "partition": "ref2va_pruned", "sample_audio": False,
            "dit_ref2va_pruned_path": path(root, "dit"), "text_encoder_path": path(root, "text_encoder"),
            "video_vae_path": path(root, "video_vae"), "audio_vae_path": path(root, "audio_vae"),
        },
    }
