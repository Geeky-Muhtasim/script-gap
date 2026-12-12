"""Remove evaluation-benchmark images from the merged caption table, split by image group,
and draw the 100K training set.

Input : data/captions/merged/captions_all.jsonl  (from build_captions.py)
        data/processed/items.jsonl               (all benchmark items; every image is excluded)
Output: data/captions/final/
          train.jsonl   TRAIN_SIZE (image, caption) records
          val.jsonl     human captions of VAL_IMAGES held-out images
          test.jsonl    human captions of TEST_IMAGES held-out images
          eval_overlap.csv   caption images matched to a benchmark image (removed), with distance
          split_report.md
A benchmark match is byte-identical (md5) or near (same dHash thresholds as build_captions.py).
Whole img_groups move together, so no near-copy crosses train/val/test.
Usage: .venv\\Scripts\\python scripts\\captions\\make_caption_splits.py
"""
import collections
import importlib.util
import json
import random
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bc", ROOT / "scripts" / "captions" / "build_captions.py")
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

MERGED = ROOT / "data" / "captions" / "merged"
FINAL = ROOT / "data" / "captions" / "final"
SEED = 2027
TRAIN_SIZE = 100_000
VAL_IMAGES = 500
TEST_IMAGES = 1_000
MAX_MT_PER_IMAGE = 2  # BanglaView captions per Flickr30k image used in train (diversity of images)


def main(dry=False):
    global FINAL, TRAIN_SIZE, VAL_IMAGES, TEST_IMAGES
    rows = [json.loads(l) for l in open(MERGED / "captions_all.jsonl", encoding="utf-8")]
    items = [json.loads(l) for l in open(ROOT / "data" / "processed" / "items.jsonl", encoding="utf-8")]
    bench = sorted({it["image_path"] for it in items})
    if dry:  # small slice to test the logic quickly: --dry
        FINAL = FINAL.parent / "final_dry"
        keep = set(sorted({r["img_group"] for r in rows})[:1500])
        rows = [r for r in rows if r["img_group"] in keep]
        bench = bench[:150] + [p for p in bench if "Chitrojera" in p][:150]
        TRAIN_SIZE, VAL_IMAGES, TEST_IMAGES = 5000, 30, 60
    FINAL.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows):,} captions; {len(bench):,} benchmark images to exclude", flush=True)

    # ---- hashes: caption images from the cache, benchmark images computed (and cached)
    bc.OUT = MERGED
    cap_paths = {ROOT / r["image_path"] for r in rows}
    bench_paths = [ROOT / p for p in bench if (ROOT / p).exists()]
    missing_bench = len(bench) - len(bench_paths)
    H = bc.load_hashes(cap_paths | set(bench_paths))

    # index caption images by 64-bit bands
    img_of_path = {}
    for r in rows:
        img_of_path.setdefault(ROOT / r["image_path"], r["image_id"])
    by_md5 = {}
    bands = [(k * 9, min(64, k * 9 + 9)) for k in range(8) if k * 9 < 64]
    buckets = [collections.defaultdict(list) for _ in bands]
    for p, iid in img_of_path.items():
        h = H[p]
        if h.get("dh") is None:
            continue
        by_md5.setdefault(h["md5"], []).append(iid)
        for b, (lo, hi) in enumerate(bands):
            buckets[b][(h["dh"] >> lo) & ((1 << (hi - lo)) - 1)].append((iid, h["dh"], h["dh16"]))

    hit = {}  # caption image_id -> (benchmark path, kind, distance)
    for bp in bench_paths:
        h = H[bp]
        if h.get("dh") is None:
            continue
        for iid in by_md5.get(h["md5"], []):
            hit[iid] = (bp.relative_to(ROOT).as_posix(), "md5", 0)
        for b, (lo, hi) in enumerate(bands):
            for iid, d8, d16 in buckets[b].get((h["dh"] >> lo) & ((1 << (hi - lo)) - 1), []):
                if iid in hit:
                    continue
                if (bin(d8 ^ h["dh"]).count("1") <= bc.DH64_MAX
                        and bin(d16 ^ h["dh16"]).count("1") <= bc.DH256_MAX):
                    hit[iid] = (bp.relative_to(ROOT).as_posix(), "dhash", bin(d16 ^ h["dh16"]).count("1"))

    bad_groups = {r["img_group"] for r in rows if r["image_id"] in hit}
    with open(FINAL / "eval_overlap.csv", "w", encoding="utf-8", newline="") as f:
        f.write("caption_image,benchmark_image,match,dhash256_distance\n")
        for iid, (bp, kind, d) in sorted(hit.items()):
            f.write(f"{iid},{bp},{kind},{d}\n")
    n_before = len(rows)
    removed_by_src = collections.Counter(r["source"] for r in rows if r["img_group"] in bad_groups)
    rows = [r for r in rows if r["img_group"] not in bad_groups]
    print(f"benchmark overlap: {len(hit)} caption images, {len(bad_groups)} groups, "
          f"{n_before - len(rows):,} captions removed", flush=True)

    # ---- split by group: val/test from groups that have human captions, stratified by source
    rng = random.Random(SEED)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["img_group"]].append(r)
    human_groups = collections.defaultdict(list)  # main human source -> groups
    for g, rs in groups.items():
        hs = [r["source"] for r in rs if r["kind"] == "human"]
        if hs:
            human_groups[collections.Counter(hs).most_common(1)[0][0]].append(g)
    n_h = sum(len(v) for v in human_groups.values())
    held = {"val": set(), "test": set()}
    for src, gs in sorted(human_groups.items()):
        gs = sorted(gs)
        rng.shuffle(gs)
        nv = round(VAL_IMAGES * len(gs) / n_h)
        nt = round(TEST_IMAGES * len(gs) / n_h)
        held["test"].update(gs[:nt])
        held["val"].update(gs[nt:nt + nv])
    out = {}
    for s in ("val", "test"):  # held-out sets: human captions only
        out[s] = [dict(r, split=s) for g in sorted(held[s]) for r in groups[g] if r["kind"] == "human"]

    # ---- train: every human caption left, then BanglaView to reach TRAIN_SIZE,
    # preferring Flickr30k images with no human caption and at most MAX_MT_PER_IMAGE per image
    train_groups = [g for g in groups if g not in held["val"] and g not in held["test"]]
    human = [r for g in train_groups for r in groups[g] if r["kind"] == "human"]
    need = TRAIN_SIZE - len(human)
    mt_by_img = collections.defaultdict(list)
    has_human = {r["image_id"] for r in human}
    for g in train_groups:
        for r in groups[g]:
            if r["kind"] != "human":
                mt_by_img[r["image_id"]].append(r)
    fresh = sorted(i for i in mt_by_img if i not in has_human)
    shared = sorted(i for i in mt_by_img if i in has_human)
    rng.shuffle(fresh)
    rng.shuffle(shared)
    mt = []
    for pool in (fresh, shared):
        for rnd in range(MAX_MT_PER_IMAGE):
            for i in pool:
                if len(mt) >= need:
                    break
                caps = mt_by_img[i]
                if rnd < len(caps):
                    if rnd == 0:
                        rng.shuffle(caps)
                    mt.append(caps[rnd])
    if need > 0 and len(mt) < need:
        print(f"WARNING: only {len(mt):,} machine-refined captions available, need {need:,}")
    train = human + mt[:max(0, need)]
    rng.shuffle(train)
    out["train"] = [dict(r, split="train") for r in train]

    for s, rs in out.items():
        with open(FINAL / f"{s}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- checks and report
    ids = {s: {r["img_group"] for r in rs} for s, rs in out.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    rep = ["# Caption dataset: splits\n",
           f"Benchmark images checked: {len(bench):,} (from data/processed/items.jsonl; {missing_bench} files missing).",
           f"Caption images matching a benchmark image: {len(hit)} "
           f"({sum(v[1] == 'md5' for v in hit.values())} byte-identical, "
           f"{sum(v[1] == 'dhash' for v in hit.values())} near); their {len(bad_groups)} groups removed, "
           f"{n_before - len(rows):,} captions. Listed in eval_overlap.csv.\n"]
    if removed_by_src:
        rep.append("Removed captions by source: " + ", ".join(f"{k} {v:,}" for k, v in removed_by_src.most_common()) + "\n")
    rep += ["| split | captions | images | image groups | human | mt_refined |", "|---|---|---|---|---|---|"]
    for s in ("train", "val", "test"):
        rs = out[s]
        rep.append(f"| {s} | {len(rs):,} | {len({r['image_id'] for r in rs}):,} | {len(ids[s]):,} | "
                   f"{sum(r['kind'] == 'human' for r in rs):,} | {sum(r['kind'] != 'human' for r in rs):,} |")
    rep.append("\n## By source\n")
    rep += ["| source | train | val | test |", "|---|---|---|---|"]
    for src in bc.SOURCES:
        rep.append(f"| {src} | " + " | ".join(f"{sum(r['source'] == src for r in out[s]):,}" for s in ("train", "val", "test")) + " |")
    rep.append(f"\nSeed {SEED}. Held-out sets use human captions only and are stratified by each "
               f"group's main human source. No image group appears in two splits (checked).")
    txt = "\n".join(rep)
    (FINAL / "split_report.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main(dry="--dry" in sys.argv)
