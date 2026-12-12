"""Merge the Bangla caption datasets in data/captions/<source>/ into one cleaned table.

Output (data/captions/merged/):
  captions_all.jsonl  one record per (image, caption): cap_id, image_id, image_path, source, kind
                      (human / mt_refined), src_split, caption_bn, n_words, and dup_of when the
                      caption came with a duplicate copy of the image
  image_hashes.json   cache of md5 + 64-bit dHash per image file (makes re-runs fast)
  build_report.md     per-source counts, every cleaning step, duplicate groups, skipped sources

Duplicate images: byte-identical files (md5) and resized/re-encoded copies (dHash Hamming
distance, see DH64_MAX/DH256_MAX) are folded into one canonical image (first source in SOURCES order),
with all captions pooled. Image files are located by name anywhere under the source folder,
so the archive's folder nesting does not matter. A source is skipped if its folder is empty.
Usage (Windows):  .venv\\Scripts\\python scripts\\captions\\build_captions.py
"""
import collections
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / "data" / "captions"
OUT = CAP / "merged"
BN = re.compile(r"[ঀ-৿]")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_WORDS = 2
DH64_MAX = 6    # candidate filter on the 64-bit dHash
DH256_MAX = 30  # confirmation on the 256-bit dHash: resized copy ~2, re-edited copy ~28,
                # different photos with a similar layout 54+ (checked by eye on BNATURE/Flickr8k)
# Order = priority for the canonical copy of a duplicated image. BanglaLekha excluded by decision.
SOURCES = ["bnature", "bnlit", "mendeley_bic", "bancap", "banglaview"]
KIND = {"bnature": "human", "bnlit": "human", "mendeley_bic": "human", "bancap": "human",
        "banglaview": "mt_refined"}
log = collections.Counter()


def norm_key(s):
    return re.sub(r"[\s।.,!?'\"-]", "", s)


# ---------------------------------------------------------------- cleaning
VSIGNS = "\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc"


def fix_script(t):
    """Typing slips that leave a caption unpronounceable: '৷' (U+09F7) used as danda, a vowel
    sign after another vowel sign or at a word start, a hasanta before a vowel sign or at a word end."""
    t = t.replace("\u09f7", "\u0964")
    t = t.replace("\u0985\u09be", "\u0986")  # অ + া typed for আ
    t = re.sub(f"\u0981([{VSIGNS}])", "\\1\u0981", t)  # chandrabindu typed before the vowel sign
    t = re.sub("\u09bc+", "\u09bc", t)  # doubled nukta
    t = re.sub(f"(?<=[\u0981-\u0983])[{VSIGNS}]+", "", t)  # vowel sign after ং ঃ ঁ
    t = re.sub(f"(?<=[\u0985-\u0994])[{VSIGNS}]+", "", t)  # vowel sign after an independent vowel
    t = re.sub(f"([{VSIGNS}])[{VSIGNS}]+", r"\1", t)
    t = re.sub(f"(^|[\\s\u0964,.!?'\"-])[{VSIGNS}\u09cd]+", r"\1", t)
    t = re.sub(f"\u09cd(?=[{VSIGNS}])", "", t)
    t = re.sub("(?<=[^\u0995-\u09b9\u09dc\u09dd\u09df])\u09cd", "", t)  # hasanta after a non-consonant
    t = re.sub("\u09cd(?=$|[\\s\u0964,.!?'\"-])", "", t)
    return t


def clean(text, source):
    """Return a list of cleaned captions (a raw line may hold more than one)."""
    t = unicodedata.normalize("NFC", str(text)).replace("‌", "").replace("‍", "")
    parts = [t]
    if source == "bnature":
        # Annotators' file numbers leaked in: "<cap A> 1278.png <cap B>" is two captions of the
        # same image (1278 = jpg id + 421, the annotation sheet's numbering).
        if re.search(r"\d+\.png", t):
            log["bnature: line split at embedded NNNN.png"] += 1
        parts = re.split(r"\s*\d+\.png\s*", t)
    res = []
    for p in parts:
        q2 = re.sub(r"^\s*png\s*", "", p, flags=re.I)
        if q2 != p:
            log[f"{source}: leading 'png' removed"] += 1
        q = q2
        q2 = re.sub(r"^[A-Za-z]{1,2}(?=[ঀ-৿])", "", q)
        q2 = re.sub(r"(?<=[ঀ-৿।])[A-Za-z]{1,2}\s*$", "", q2)
        if q2 != q:
            log[f"{source}: stray Latin letter removed"] += 1
        q = re.sub(r"\s+", " ", q2).strip()
        q2 = fix_script(q)
        if q2 != q:
            log[f"{source}: Bangla typing slip fixed (stray vowel sign or hasanta, wrong danda)"] += 1
        q = q2
        if q:
            res.append(q)
    return res


# ---------------------------------------------------------------- helpers
def image_index(folder):
    """lower-cased filename -> path, first found (archives sometimes hold the same folder twice)."""
    idx = {}
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in IMG_EXT and p.is_file():
            idx.setdefault(p.name.lower(), p)  # annotations and files disagree on .jpg/.JPG
            idx.setdefault("\0" + p.stem.lower(), p)  # ...and sometimes on .jpg vs .jpeg/.png
    return idx


def look(idx, name):
    """Image path for an annotation's file name: exact (case-insensitive), else same stem."""
    p = idx.get(name.lower())
    if p is None:
        p = idx.get("\0" + Path(name).stem.lower())
        if p is not None:
            log["all: image matched by name with a different extension"] += 1
    return p


def read_xlsx(data):
    """First sheet of an .xlsx (bytes) as a list of row lists; stdlib only."""
    z = zipfile.ZipFile(io.BytesIO(data))
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        ss = ["".join(t.itertext()) for t in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    rows = []
    for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//m:row", ns):
        vals = {}
        for c in r.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r"))[0]
            v = c.find("m:v", ns)
            if c.get("t") == "inlineStr":
                vals[col] = "".join(c.itertext())
            elif v is not None:
                vals[col] = ss[int(v.text)] if c.get("t") == "s" else v.text
        rows.append([vals.get(k, "") for k in ("A", "B", "C", "D")])
    return rows


# ---------------------------------------------------------------- parsers
# Each yields (image_name, image_path or None, src_split, raw_caption).
def parse_bnature(folder):
    """caption/caption.txt: '<n>.jpg<spaces><caption>'; split lists in train/validation/test.txt."""
    split_of = {}
    for s in ("train", "validation", "test"):
        for name in (folder / "caption" / f"{s}.txt").read_text(encoding="utf-8-sig").split():
            split_of[name] = s
    idx = image_index(folder)
    for line in (folder / "caption" / "caption.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            log["bnature: line with image name but no caption"] += 1
            continue
        yield parts[0], look(idx, parts[0]), split_of.get(parts[0], ""), parts[1]


def parse_bnlit(folder):
    """'<image> # <caption>' (one caption per image); images from the 500x375 .rar."""
    ann = next(folder.glob("Annotation-*Full Dataset*"))
    split_of = {}
    for s, pat in (("train", "Train-Annotation-*"), ("test", "Test-Annotation-*")):
        for f in folder.glob(pat):
            for line in f.read_text(encoding="utf-8-sig").splitlines():
                m = re.match(r"^(\S+?\.(?:jpe?g|png))\s*#", line, re.I)
                if m:
                    split_of[m[1]] = s
    sub = [d for d in folder.iterdir() if d.is_dir() and "500_375" in d.name]  # not the 224x224 copy
    idx = image_index(sub[0]) if sub else {}
    if not idx:
        raise FileNotFoundError("no images: extract the 500_375 .rar inside data/captions/bnlit/")
    for line in ann.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        m = re.match(r"^(\S+?\.(?:jpe?g|png))\s*#\s*(.*?)\s*$", line, re.I)
        if not m:
            log["bnlit: unparsed line"] += 1
            continue
        yield m[1], look(idx, m[1]), split_of.get(m[1], ""), m[2]


def parse_mendeley_bic(folder):
    """captioning.xlsx (image_name, caption), images in .../image/. Reads the xlsx from the
    extracted folder, else from inside the nested zip."""
    xl = next(folder.rglob("captioning.xlsx"), None)
    if xl is not None:
        rows = read_xlsx(xl.read_bytes())
    else:
        raise FileNotFoundError("extract 'Bangla Image Captioning.zip' and the zip inside it")
    idx = image_index(folder)
    if not idx:
        raise FileNotFoundError("no images: extract the zip inside 'Bangla Image Captioning.zip'")
    for name, cap, *_ in rows[1:]:
        if name and cap:
            yield name.strip(), look(idx, name.strip()), "", cap


def parse_bancap(folder):
    """BAN-Cap_captiondata.csv: caption_id (<flickr8k>.jpg#k), english, bengali.
    Images: Flickr8k in data/captions/flickr8k_images/."""
    idx = image_index(CAP / "flickr8k_images")
    if not idx:
        raise FileNotFoundError("no images in data/captions/flickr8k_images/")
    with open(folder / "BAN-Cap_captiondata.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            name = r["caption_id"].split("#")[0]
            yield name, look(idx, name), "", r["bengali_caption"]


def parse_banglaview(folder):
    """banglaview_dataset.xlsx: '<flickr30k>.jpg#k', caption. Images: Flickr30k."""
    idx = image_index(CAP / "flickr30k_images")
    if not idx:
        raise FileNotFoundError("no images: extract the Flickr30k zip inside data/captions/flickr30k_images/")
    for name, cap, *_ in read_xlsx(next(folder.glob("*.xlsx")).read_bytes()):
        if "#" not in name:
            continue  # header
        img = name.split("#")[0].strip()
        yield img, look(idx, img), "", cap


PARSERS = {"bnature": parse_bnature, "bnlit": parse_bnlit, "mendeley_bic": parse_mendeley_bic,
           "bancap": parse_bancap, "banglaview": parse_banglaview}


# ---------------------------------------------------------------- image hashing
def dhash(path):
    """64-bit dHash (8x9) for candidate search and 256-bit dHash (16x17) for confirmation."""
    with Image.open(path) as im:
        g = im.convert("L")
    out = []
    for n in (8, 16):
        px = list(g.resize((n + 1, n), Image.LANCZOS).getdata())
        bits = 0
        for row in range(n):
            for col in range(n):
                bits = (bits << 1) | (px[row * (n + 1) + col] > px[row * (n + 1) + col + 1])
        out.append(bits)
    return out


def load_hashes(paths):
    cache_f = OUT / "image_hashes.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    out, new = {}, 0
    for i, p in enumerate(sorted(paths)):
        rel = p.relative_to(ROOT).as_posix()
        st = p.stat()
        sig = f"{st.st_size}:{int(st.st_mtime)}"
        c = cache.get(rel)
        if not c or c["sig"] != sig or "dh16" not in c:
            try:
                d8, d16 = dhash(p)
                c = {"sig": sig, "md5": hashlib.md5(p.read_bytes()).hexdigest(), "dh": d8, "dh16": d16}
            except Exception as e:  # noqa: BLE001  unreadable image
                c = {"sig": sig, "md5": "", "dh": None, "err": str(e)[:80]}
            cache[rel] = c
            new += 1
            if new % 500 == 0:
                print(f"  hashed {new} new images ({i + 1}/{len(paths)})", flush=True)
                cache_f.write_text(json.dumps(cache))
        out[p] = c
    cache_f.write_text(json.dumps(cache))
    return out


def near_dup_groups(items):
    """items: list of (id, dh64, dh256), in priority order. Candidates: 64-bit Hamming
    <= DH64_MAX (7-band pigeonhole); confirmed if 256-bit Hamming <= DH256_MAX. No chaining:
    each image joins a group only if it matches that group's leader directly."""
    h8 = {i: a for i, a, _ in items}
    h16 = {i: b for i, _, b in items}
    match = collections.defaultdict(set)
    edges = [(k * 9, min(64, k * 9 + 9)) for k in range(8) if k * 9 < 64]  # 8 bands >= 7 needed
    for lo, hi in edges:
        buckets = collections.defaultdict(list)
        for i, a, _ in items:
            buckets[(a >> lo) & ((1 << (hi - lo)) - 1)].append(i)
        for bk in buckets.values():
            if len(bk) > 600:  # flat images (blank, one colour) share hashes; skip
                continue
            for x in range(len(bk)):
                for y in range(x + 1, len(bk)):
                    p, q = bk[x], bk[y]
                    if (bin(h8[p] ^ h8[q]).count("1") <= DH64_MAX
                            and bin(h16[p] ^ h16[q]).count("1") <= DH256_MAX):
                        match[p].add(q)
                        match[q].add(p)
    groups, assigned = {}, set()
    for i, _, _ in items:  # priority order
        if i in assigned:
            continue
        members = [i] + [j for j in sorted(match[i], key=order.get) if j not in assigned]
        assigned.update(members)
        groups[i] = members
    return groups


order = {}


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, per, skipped = [], {}, []
    for src in SOURCES:
        folder = CAP / src
        if not folder.exists() or not any(folder.iterdir()):
            skipped.append(f"{src} (not downloaded)")
            continue
        seen, n_raw, n_cap = set(), 0, 0
        try:
            for img, path, split, raw in PARSERS[src](folder):
                n_raw += 1
                if path is None:
                    log[f"{src}: image file not found"] += 1
                    continue
                for cap in clean(raw, src):
                    if not BN.search(cap):
                        log[f"{src}: dropped, no Bangla"] += 1
                        continue
                    nw = len(cap.split())
                    if nw < MIN_WORDS:
                        log[f"{src}: dropped, < {MIN_WORDS} words"] += 1
                        continue
                    key = (img, norm_key(cap))
                    if key in seen:
                        log[f"{src}: dropped, duplicate caption for same image"] += 1
                        continue
                    seen.add(key)
                    n_cap += 1
                    rows.append({"cap_id": f"{src}_{n_cap:06d}", "image_id": f"{src}/{img}",
                                 "image_path": path.relative_to(ROOT).as_posix(), "_path": path,
                                 "source": src, "kind": KIND[src], "src_split": split,
                                 "caption_bn": cap, "n_words": nw})
        except FileNotFoundError as e:
            skipped.append(f"{src} ({e})")
            rows = [r for r in rows if r["source"] != src]
            continue
        per[src] = n_raw
        print(f"{src}: {n_raw:,} raw lines, {n_cap:,} captions", flush=True)

    # ---- duplicate images
    for r in rows:
        order.setdefault(r["image_id"], len(order))
    paths = {r["_path"] for r in rows}
    print(f"hashing {len(paths):,} image files (cached after the first run)...", flush=True)
    H = load_hashes(paths)
    img_path = {r["image_id"]: r["_path"] for r in rows}
    bad = [i for i, p in img_path.items() if H[p]["dh"] is None]
    for i in bad:
        log["all: dropped, unreadable image file"] += 1
    rows = [r for r in rows if r["image_id"] not in set(bad)]
    img_path = {i: p for i, p in img_path.items() if i not in set(bad)}
    # exact (md5) first, then near (dHash) on one representative per md5
    by_md5 = collections.defaultdict(list)
    for i in sorted(img_path, key=order.get):
        by_md5[H[img_path[i]]["md5"]].append(i)
    reps = [(v[0], H[img_path[v[0]]]["dh"], H[img_path[v[0]]]["dh16"]) for v in by_md5.values()]
    near = near_dup_groups(reps)
    # Byte-identical copies are the same picture: fold them and pool their captions.
    # Near-duplicates (dHash) are often burst shots or, rarely, different photos with the same
    # layout (checked by eye), so they keep their own captions and only share img_group, which
    # puts them in the same train/val/test split later (no leakage).
    canon = {i: v[0] for v in by_md5.values() for i in v}
    group = {}
    for root, members in near.items():
        allm = [i for m in members for i in by_md5[H[img_path[m]]["md5"]]]
        c = min(allm, key=order.get)
        for i in allm:
            group[i] = c
    n_exact = sum(len(v) - 1 for v in by_md5.values())
    n_near = sum(len(m) - 1 for m in near.values())
    log["all: image copies folded, byte-identical (md5)"] = n_exact
    log["all: near-duplicate images (dHash) grouped for splitting, captions kept separate"] = n_near
    cross = collections.Counter()
    for root, members in near.items():
        allm = [i for m in members for i in by_md5[H[img_path[m]]["md5"]]]
        srcs = sorted({i.split("/")[0] for i in allm})
        if len(srcs) > 1:
            cross[" + ".join(srcs)] += 1

    kept, seen_key = [], set()
    for r in rows:
        c = canon[r["image_id"]]
        g = group[r["image_id"]]
        key = (c, norm_key(r["caption_bn"]))
        if key in seen_key:
            log["all: dropped, same caption already on the canonical image"] += 1
            continue
        seen_key.add(key)
        r = dict(r)
        if c != r["image_id"]:
            r.update(dup_of=r["image_id"], image_id=c, image_path=img_path[c].relative_to(ROOT).as_posix())
        r["img_group"] = canon[g]
        r.pop("_path")
        kept.append(r)
    rows = kept

    with open(OUT / "captions_all.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- report
    rep = ["# Merged caption table: build report\n",
           "| source | kind | raw lines | captions kept | images it contributes captions to |",
           "|---|---|---|---|---|"]
    for s in per:
        rs = [r for r in rows if r["source"] == s]
        rep.append(f"| {s} | {KIND[s]} | {per[s]:,} | {len(rs):,} | {len({r['image_id'] for r in rs}):,} |")
    hum = [r for r in rows if r["kind"] == "human"]
    rep += [f"| **total** | | {sum(per.values()):,} | {len(rows):,} | {len({r['image_id'] for r in rows}):,} |",
            f"| of which human-written | | | {len(hum):,} | {len({r['image_id'] for r in hum}):,} |", ""]
    nw = [r["n_words"] for r in rows]
    if nw:
        rep.append(f"Caption length in words: min {min(nw)}, mean {sum(nw)/len(nw):.1f}, max {max(nw)}.\n")
    rep.append("## Cleaning and de-duplication steps\n")
    rep += [f"- {k}: {v:,}" for k, v in sorted(log.items())] or ["- none"]
    rep.append("\n## Duplicate or near-duplicate image groups that span sources\n")
    rep += [f"- {k}: {v:,} groups" for k, v in cross.most_common()] or ["- none"]
    rep.append("\n## Skipped sources\n")
    rep += [f"- {s}" for s in skipped] or ["- none"]
    rep.append("\n## Sample\n")
    rep += [f"- `{r['image_id']}` ({r['source']}) {r['caption_bn']}" for r in rows[:: max(1, len(rows) // 10)][:10]]
    txt = "\n".join(rep)
    (OUT / "build_report.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
