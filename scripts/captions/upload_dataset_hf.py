"""Upload the packed caption dataset to a PUBLIC Hugging Face dataset repository.

Run on your PC after make_portable_dataset.py has written data/captions/script_gap_captions_100k.zip.
Sign in once in your own terminal (never paste the token into a chat or a file you share):
    .venv\\Scripts\\hf auth login          (a token with write access, from huggingface.co/settings/tokens)
Then:
    .venv\\Scripts\\python scripts\\captions\\upload_dataset_hf.py --repo YOUR_NAME_OR_ORG/script-gap-captions-100k

The repository is public: anyone can download it, no login needed:
    hf download YOUR_NAME_OR_ORG/script-gap-captions-100k --repo-type dataset --local-dir .
    unzip script_gap_captions_100k.zip          (into the project folder)
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "data" / "captions" / "script_gap_captions_100k.zip"

CARD = """---
license: other
license_name: mixed-source-licences
task_categories:
- image-to-text
language:
- bn
pretty_name: Script Gap paired Bangla / romanized captions (100K)
---

# Script Gap: paired Bangla and romanized image captions (100K)

Paired Bangla / romanized-Bangla image captions for studying and reducing the gap between native-script
and romanized input in vision-language models. Assembled from existing datasets, which keep their own
licences and should be cited when this data is used: BNATURE, BNLIT, Bangla Image Captioning
(Mendeley Data), BAN-Cap (Flickr8k images) and BanglaView (Flickr30k images).

`script_gap_captions_100k.zip` unpacks to

- `data/captions/final/train_rom.jsonl`: {n_train} captions (one romanized form each: 60% rule-based,
  20% sampled spelling variants, 20% faithful BTLIT) with Bangla-to-romanized word alignments
- `data/captions/final/val_rom.jsonl`, `test_rom.jsonl`: {n_val} / {n_test} held-out human captions with
  every form (RULE, VAR1, BTLIT, ISO, ISO_F)
- `data/captions/images/`: the images, scaled to at most 448 px on the long side

Images that also occur in the evaluation benchmarks were removed. Each record keeps
`original_image_path` and `source`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. your-name/script-gap-captions-100k")
    a = ap.parse_args()
    assert ZIP.exists(), f"{ZIP} not found: run scripts/captions/make_portable_dataset.py first"
    counts = {}
    with __import__("zipfile").ZipFile(ZIP) as z:
        for s in ("train", "val", "test"):
            counts[s] = sum(1 for _ in z.read(f"data/captions/final/{s}_rom.jsonl").splitlines())
    api = HfApi()
    print("signed in as:", api.whoami()["name"])
    api.create_repo(a.repo, repo_type="dataset", private=False, exist_ok=True)
    card = CARD.format(n_train=f"{counts['train']:,}", n_val=f"{counts['val']:,}", n_test=f"{counts['test']:,}")
    api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=a.repo,
                    repo_type="dataset", commit_message="dataset card")
    print(f"uploading {ZIP.name} ({ZIP.stat().st_size / 2 ** 30:.2f} GB)...", flush=True)
    api.upload_file(path_or_fileobj=str(ZIP), path_in_repo=ZIP.name, repo_id=a.repo, repo_type="dataset",
                    commit_message="packed caption dataset")
    print(f"done: https://huggingface.co/datasets/{a.repo} (public)")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
