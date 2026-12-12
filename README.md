# Script Gap: early-layer alignment for romanized Bangla in vision-language models

Code for training and evaluating the early-layer alignment method: a vision-language model
(Qwen3-VL-8B) is first trained on Bangla image captions (Step 1), then on romanized captions with an
extra loss that pulls the romanized representations at the first K decoder layers toward the frozen
Bangla model's (Step 2). Evaluation is on the RQ1 benchmark set (5,497 Bangla VQA items) in native
script and in romanized forms.

## Layout

| Path | What |
|---|---|
| `scripts/train/adapter_train.py` | Step 1 / Step 2 training, `--tune full` or `--tune lora`, any layer range, sentence- or word-level alignment, resumable |
| `scripts/eval/downstream_eval.py` | Accuracy and gap on the benchmark items (`--set rq1`: 5,497 items; `--set rq2`: 1,568 items) |
| `scripts/captions/` | Builds the 100K paired caption dataset: merge sources, de-duplicate, remove benchmark images, split, romanize (RULE / VAR / faithful BTLIT), word-align, pack, upload |
| `scripts/romanize/` | Rule-based romanizer (`bnrom.py`) and the form generator shared with the benchmarks |
| `run_main_full.sh` | Main experiment, full training of layers 0-1 (Linux, larger GPU) |
| `run_main_lora.bat` | Main experiment, LoRA track with the K ablation (Windows, RTX 4090) |
| `run_captions.bat` | Rebuilds the caption dataset from the downloaded sources |
| `docs/TRAINING.md` | Setup, GPU memory table, commands, what to send back |
| `docs/CAPTION_SOURCES.md` | Where each caption source comes from |

## Dataset

The paired caption dataset (100,000 training captions, 1,939 validation and 3,842 test captions, 44,982
images at 448 px) is on Hugging Face: https://huggingface.co/datasets/geeky-m15/script-gap-captions-100k

## Quick start (training)

```bash
git clone https://github.com/Geeky-Muhtasim/script-gap && cd script-gap
pip install -r requirements.txt
hf download geeky-m15/script-gap-captions-100k --repo-type dataset --local-dir . && unzip script_gap_captions_100k.zip
MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct BS=4 ACCUM=2 bash run_main_full.sh
```

Data, model weights and run outputs are not stored in this repository (see `.gitignore`).
See `docs/TRAINING.md` for details.
