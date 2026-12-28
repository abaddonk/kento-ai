# Kento Ai

Swaps characters in short animated clips. You give it a clip and a picture of a new character. It redraws the clip with that character and keeps the original motion, cuts, camera and lighting.

Built on the open-weights [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) video model with a character-swap LoRA. This repo holds the rendering part.

## Status

- Solo project, in testing.
- I trained my own LoRA, starting from the public [Character Swap LoRA v1.5](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA). Its weights are not in this repo.
- 12 test clips rendered so far, about 170 seconds of video, on a rented RTX PRO 6000 (96 GB).
- `app.py` is the Modal version of that pipeline. It has not been run on Modal GPUs yet.

## How it works

1. The clip is cut into shots. Each shot is a separate job, because the model tends to skip cuts inside a shot.
2. Each shot gets one to three character images and a short description of who to replace.
3. A GPU worker renders the shots in 8 steps at up to 1344×768.
4. The shots are joined, upscaled and matched to the original audio on a local machine. That part is not in this repo.

Render time per shot on an RTX PRO 6000, 8 steps:

| Size | 39 frames | 56 frames | 124 frames |
|---|---|---|---|
| 768×768 | 46 s | 70 s | 196 s |
| 1344×768 | 67–108 s | 145–157 s | not measured |

Rendering takes 44–56 GB of GPU memory.

## Usage

```
pip install modal
modal run app.py::download
modal run app.py::swap --folder my_clip --dry
modal run app.py::swap --folder my_clip
```

`my_clip` needs a `shots.json` like the one in [example](example/shots.json), plus the scenes and character images it names. Scenes are 24 fps, without audio, and 22, 39, 56, 73, 90, 107 or 124 frames long. Results go to `my_clip/output`.

`--containers 3` splits the shots between three GPUs. `--lora NAME` uses your own LoRA from the volume.

## Known limits

- The new character's mouth sometimes opens when it should stay closed.
- Fast hits can land a few frames late in long shots.
- Motion blur on cuts is often lost and has to be added back.
- With two people in a shot, both have to be described, or the second one can turn into the first.

## Use and license

Meant for cartoon and stylized characters, not for the likeness of real people.

Powered by MiniMax H3. The model has its own license, which does not cover the US, EU, UK or South Korea. For that reason `app.py` runs only in Canada, Japan, Australia and India, and this repo has no sample outputs.
