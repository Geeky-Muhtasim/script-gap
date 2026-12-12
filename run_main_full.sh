#!/usr/bin/env bash
# MAIN EXPERIMENT, full-training track (for a machine with a larger GPU; Linux).
# Mentor's methodology on all 100K captions, Qwen3-VL-8B, every weight of decoder layers 0-1 trained
# (+ the image-to-text projection in Step 1). beta (Bangla preservation) is OFF.
# Setup and data to copy: see TRAINING_README.md.  Run from the project folder:  bash run_main_full.sh
# Afterwards send back the whole runs/main_full_q3vl8b_* folders (trained.pt, logs, summaries).
# Interrupted? Run it again: finished runs are skipped, an unfinished one resumes from its checkpoint.
set -u
export PYTHONIOENCODING=utf-8

# --- set these for the machine -------------------------------------------------------------
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen3-VL-8B-Instruct}"   # local copy of Qwen/Qwen3-VL-8B-Instruct
BS="${BS:-4}"; ACCUM="${ACCUM:-2}"     # effective batch must stay 8 (BS x ACCUM):
                                       #  24 GB: BS=2 ACCUM=4 (slow, spills) | 40-48 GB: BS=4 ACCUM=2 | 80 GB: BS=8 ACCUM=1
OPTIM="${OPTIM:-auto}"                 # auto = 8-bit Adam (needs bitsandbytes); adamw on 80 GB GPUs
WORKERS="${WORKERS:-8}"
# ---------------------------------------------------------------------------------------------

T="python scripts/train/adapter_train.py --model qwen3vl_8b --model-path $MODEL_PATH --tune full --n 0 \
   --bs $BS --accum $ACCUM --optim $OPTIM --workers $WORKERS"
M=runs/main_full_q3vl8b
mkdir -p runs/logs
FAIL=runs/logs/main_full_failures.txt

if [ ! -f "$M"_bn/summary.json ]; then
  echo "[1/4] Step 1: Bangla model (layers 0-1 + projection)"
  $T --stage bn --layers 0-1 --out "$M"_bn > runs/logs/main_full_bn.log 2>&1 || { echo "Step 1 failed" >> $FAIL; exit 1; }
fi

run () {  # $1 part label, $2 name, rest: extra args
  local part=$1; local name=$2; shift 2
  if [ -f "$M"_"$name"/summary.json ]; then echo "$name already done"; return; fi
  echo "[$part] Step 2: $name"
  $T --stage rom "$@" --bn-run "$M"_bn --out "$M"_"$name" > runs/logs/main_full_"$name".log 2>&1 || echo "$name failed" >> $FAIL
}
run 2/4 K2_sent --layers 0-1 --align sent --alpha 1
run 3/4 K2_none --layers 0-1 --align none
run 4/4 K2_word --layers 0-1 --align word --alpha 1

# Optional, if the GPU has 80 GB: full training at deeper K (does not fit on 24-48 GB)
# run 5/5 K4_sent --layers 0-3 --align sent --alpha 1

# Optional downstream check here (needs data/processed, data/romanized, data/raw); otherwise it is run
# on the main PC after the run folders are sent back.
# python scripts/eval/downstream_eval.py --set rq1 --model-path "$MODEL_PATH" --runs base "$M"_bn "$M"_K2_sent "$M"_K2_none "$M"_K2_word

echo "DONE. Failures (if any): $FAIL"
