# Early-layer training: how to run

Script: `scripts/train/adapter_train.py`. Downstream check (main PC): `scripts/eval/downstream_eval.py`.
Both work on Windows and Linux, on one GPU.

## Two training modes

| | `--tune lora` | `--tune full` (default) |
|---|---|---|
| What is trained | Low-rank adapters (r = 16) on every linear layer of the chosen decoder layers | Every weight of the chosen decoder layers |
| Step 1 also trains | The image-to-text projection (merger + DeepStack mergers), fully | Same |
| Learning rate (default) | 2e-4 | 1e-5 |
| Optimizer (default) | torch AdamW | 8-bit AdamW (bitsandbytes); fp32 master weights for the trained layers |
| Frozen Bangla reference in Step 2 | Same weights with the new adapter switched off | A bf16 copy of only the trained layers, swapped in for its pass |
| Saved files | `adapter/` (+ `projection.pt` in Step 1) | `trained.pt` (every changed weight; Step 2 includes Step 1's) |

Step 2 can start from a Step 1 run of either mode. Results are comparable across machines as long as
`--tune`, `--layers`, `--n`, `--epochs`, the effective batch (`--bs` x `--accum` = 8), `--lr` and `--seed` match.

## GPU memory (Qwen3-VL-8B, bf16, images at most 448 px on the long side)

| Setting | 24 GB (RTX 4090) | 40-48 GB | 80 GB |
|---|---|---|---|
| LoRA, any K | `--bs 4 --accum 2` (measured peak 20.8 GB) | `--bs 8 --accum 1` | `--bs 8 --accum 1` |
| Full, K = 2 (about 390M trained weights) | `--bs 2 --accum 4` | `--bs 4 --accum 2` | `--bs 8 --accum 1 --optim adamw` |
| Full, K = 4 | `--bs 1 --accum 8`, may not fit | `--bs 4 --accum 2` | `--bs 8 --accum 1` |
| Full, K = 9 to 14 (25 to 40% depth) | does not fit: use LoRA | `--bs 2 --accum 4` | `--bs 8 --accum 1` |

Speed on the 4090 (LoRA, K = 2): about 1.2 s per step of 8 captions, so about 4 to 5 hours per epoch of 100K captions.

## Setup on another machine

1. `git clone https://github.com/Geeky-Muhtasim/script-gap` and work inside that folder (the project folder).
2. Get the dataset package from the public Hugging Face repository (no login needed):
   `hf download geeky-m15/script-gap-captions-100k --repo-type dataset --local-dir .`
   and unzip `script_gap_captions_100k.zip` into the same folder. It adds
   `data/captions/final/` (train 100,000 / val 1,939 / test 3,842 captions with their romanized forms
   and word alignments) and `data/captions/images/` (the images, already at the 448 px training size).
3. Python 3.10+, then: `pip install -r requirements.txt`
   (install the CUDA build of torch for the machine first if pip would pick a CPU build).
4. Download the model `Qwen/Qwen3-VL-8B-Instruct` from Hugging Face and set `MODEL_PATH` (or edit
   `configs/models.json`).
5. `bash run_main_full.sh`, then send back every `runs/main_full_q3vl8b_*` folder.

## Commands

Step 1, Bangla model (shared by all Step 2 runs with the same tune mode):

    python scripts/train/adapter_train.py --tune full --stage bn --layers 0-1 --n 0 --bs 2 --accum 4 --out runs/full_K2_bn

Step 2 variants (alignment `sent`, `word`, or `none` for alpha = 0):

    python scripts/train/adapter_train.py --tune full --stage rom --layers 0-1 --align sent --alpha 1 \
        --bn-run runs/full_K2_bn --n 0 --bs 2 --accum 4 --out runs/full_K2_rom_sent

K ablation: change `--layers` (`0-1`, `0-3`, `0-8`, `0-13`); late-layer control: `--layers 24-25`.
`--data-root DIR` reads `DIR/data/captions/final` and its images (default: the project folder). `--n 0` uses all 100K training captions; `--n 25000` uses the same fixed 25K subset in every run (same seed).

Downstream check (the 5,497-item RQ1 benchmark set; run on the main PC, not part of the full-training package):

    python scripts/eval/downstream_eval.py --set rq1 --runs base runs/full_K2_bn runs/full_K2_rom_sent runs/full_K2_rom_none

Interrupted runs: run the same command (or the whole .sh / .bat) again. Finished runs are skipped and an
unfinished one resumes from its last checkpoint (`ckpt.pt`, saved every 500 optimizer steps, removed when the
run finishes); a resumed run reproduces the uninterrupted one exactly.

Each run folder holds `args.json`, `train_log.jsonl` (loss, seconds per step, peak memory per step),
`eval_before.json` / `eval_after.json` and `summary.json`. Send back the whole run folder.
