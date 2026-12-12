"""Pack the caption dataset for training on another machine.

Takes data/captions/final/{train,val,test}_rom.jsonl, copies every image they use once, scaled
down to at most 448 px on the long side (the size training uses; smaller images are kept as they
are), and writes a zip with the same folder layout the training script expects:

  data/captions/final/train_rom.jsonl, val_rom.jsonl, test_rom.jsonl   (image_path rewritten)
  data/captions/images/<id>.jpg

Unzip it into the project folder next to scripts/ and train as usual. Training reads exactly the
same images and captions as on this PC; only the re-encoding as JPEG (quality 95) differs.
Usage:  .venv\\Scripts\\python scripts\\captions\\make_portable_dataset.py
Output: data/captions/script_gap_captions_100k.zip
"""
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "data" / "captions" / "final"
WORK = ROOT / "data" / "captions" / "portable"
OUT_ZIP = ROOT / "data" / "captions" / "script_gap_captions_100k.zip"
MAX_SIDE = 448


def new_name(path):
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:16] + ".jpg"


def shrink(job):
    src, dst = job
    if dst.exists():
        return 0
    img = Image.open(src).convert("RGB")
    s = MAX_SIDE / max(img.size)
    if s < 1:  # same rule as adapter_train.Captions
        img = img.resize((max(32, round(img.width * s)), max(32, round(img.height * s))), Image.BICUBIC)
    img.save(dst, "JPEG", quality=95)
    return 1


def main():
    (WORK / "data" / "captions" / "images").mkdir(parents=True, exist_ok=True)
    (WORK / "data" / "captions" / "final").mkdir(parents=True, exist_ok=True)
    jobs, n_rows = {}, {}
    for split in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(FINAL / f"{split}_rom.jsonl", encoding="utf-8")]
        n_rows[split] = len(rows)
        with open(WORK / "data" / "captions" / "final" / f"{split}_rom.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                name = new_name(r["image_path"])
                jobs[r["image_path"]] = (ROOT / r["image_path"], WORK / "data" / "captions" / "images" / name)
                r = dict(r, image_path=f"data/captions/images/{name}", original_image_path=r["image_path"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{sum(n_rows.values()):,} captions, {len(jobs):,} images to pack", flush=True)
    done = 0
    with ProcessPoolExecutor() as ex:
        for i, _ in enumerate(ex.map(shrink, jobs.values(), chunksize=64)):
            done += 1
            if done % 5000 == 0:
                print(f"  images: {done:,}/{len(jobs):,}", flush=True)
    print("writing zip...", flush=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_STORED) as z:  # JPEGs do not compress
        for p in sorted((WORK / "data").rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(WORK).as_posix())
    gb = OUT_ZIP.stat().st_size / 2 ** 30
    print(f"done: {OUT_ZIP}  ({gb:.2f} GB; train {n_rows['train']:,}, val {n_rows['val']:,}, test {n_rows['test']:,} captions)")


if __name__ == "__main__":
    sys.exit(main())
