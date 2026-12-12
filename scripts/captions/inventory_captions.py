"""Inventory of the downloaded Bangla caption datasets (data/captions/<source>/).

For each source folder: unzips any .zip found (once), counts image files, and for every caption-like file
(csv, tsv, txt, json, jsonl, xlsx) reports rows, columns, the share of text that is Bangla script and three
sample rows. Writes data/captions/inventory.md. Reads only; never changes the downloaded files except unzipping.
Usage: python scripts/captions/inventory_captions.py
"""
import json
import re
import sys
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / "data" / "captions"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TXT_EXT = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".xlsx", ".xls"}
BN = re.compile(r"[ঀ-৿]")
SOURCES = ["bancap", "flickr8k_images", "banglalekha", "mendeley_bic", "bnlit", "banglaview", "flickr30k_images", "bnature", "bornon"]


def unzip_all(folder):
    done = []
    for z in folder.rglob("*.zip"):
        target = z.with_suffix("")
        if target.exists():
            continue
        try:
            with zipfile.ZipFile(z) as f:
                for m in f.namelist():  # refuse paths that would escape the folder
                    if m.startswith("/") or ".." in Path(m).parts:
                        raise ValueError(f"unsafe path in zip: {m}")
                f.extractall(target)
            done.append(z.name)
        except Exception as e:  # noqa: BLE001
            done.append(f"{z.name} (FAILED: {e})")
    return done


def bangla_share(texts):
    s = "".join(str(t) for t in texts)
    letters = [c for c in s if c.isalpha()]
    return round(sum(bool(BN.match(c)) for c in letters) / max(1, len(letters)), 2)


def read_table(p):
    import pandas as pd
    ext = p.suffix.lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if ext == ".json":
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            for v in data.values():
                if isinstance(v, list):
                    data = v
                    break
        return pd.json_normalize(data) if isinstance(data, list) else pd.DataFrame([data])
    if ext == ".jsonl":
        return pd.read_json(p, lines=True)
    if ext == ".tsv":
        return pd.read_csv(p, sep="\t", header=None, on_bad_lines="skip", encoding="utf-8", encoding_errors="replace")
    if ext == ".csv":
        return pd.read_csv(p, on_bad_lines="skip", encoding="utf-8", encoding_errors="replace")
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return pd.DataFrame({"line": [l for l in lines if l.strip()]})


def main():
    out = ["# Caption datasets: inventory\n"]
    for src in SOURCES:
        folder = CAP / src
        out.append(f"\n## {src}\n")
        if not folder.exists() or not any(folder.iterdir()):
            out.append("_empty: not downloaded yet_")
            continue
        unz = unzip_all(folder)
        if unz:
            out.append("unzipped: " + ", ".join(unz))
        imgs = [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT]
        out.append(f"image files: {len(imgs)}")
        for p in sorted(q for q in folder.rglob("*") if q.suffix.lower() in TXT_EXT):
            rel = p.relative_to(folder)
            try:
                df = read_table(p)
            except ImportError as e:
                out.append(f"- `{rel}`: cannot read ({e}); install with: .venv\\Scripts\\pip install openpyxl")
                continue
            except Exception as e:  # noqa: BLE001
                out.append(f"- `{rel}`: unreadable ({type(e).__name__}: {e})")
                continue
            text_cols = [c for c in df.columns if df[c].dtype == object]
            share = bangla_share(df[text_cols].head(200).astype(str).values.ravel()) if text_cols else 0
            out.append(f"- `{rel}`: {len(df):,} rows, columns {list(map(str, df.columns))[:8]}, Bangla-script share {share}")
            for _, r in df.head(3).iterrows():
                out.append("    - " + " | ".join(str(v)[:120] for v in r.values[:4]))
    txt = "\n".join(out)
    (CAP / "inventory.md").write_text(txt, encoding="utf-8")
    print(txt)
    print("\nwrote", CAP / "inventory.md")


if __name__ == "__main__":
    main()
