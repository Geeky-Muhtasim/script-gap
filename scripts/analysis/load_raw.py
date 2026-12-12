"""Load every raw dataset in data/raw into one table with a shared schema.

Columns:
  dataset, split, item_id, image_id, image_path, question, answer,
  options (list or None), answer_format (mcq | yesno | count | open),
  qtype (dataset's own type label), category, level, caption

answer_format is decided from the data itself, not only from labels:
  mcq    BanglaProtha (4 options)
  yesno  answer is a Bangla yes/no word
  count  answer is a number (digits or Bangla number words, optional classifier like টি/জন)
  open   everything else
"""
import ast, json, re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

YES = {"হ্যাঁ", "হ্যা", "হাঁ", "হা", "জি", "জ্বি", "হ্যাঁ।", "হ্যা।"}
NO = {"না", "না।", "নাহ", "নেই"}

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM_WORDS = {
    "শূন্য": 0, "এক": 1, "একটি": 1, "একটা": 1, "একজন": 1, "দুই": 2, "দুটি": 2, "দুইটি": 2, "দুটো": 2, "দুইজন": 2,
    "তিন": 3, "তিনটি": 3, "তিনজন": 3, "চার": 4, "চারটি": 4, "চারজন": 4, "পাঁচ": 5, "পাঁচটি": 5, "পাঁচজন": 5,
    "ছয়": 6, "ছয়টি": 6, "ছয়জন": 6, "সাত": 7, "সাতটি": 7, "সাতজন": 7, "আট": 8, "আটটি": 8, "আটজন": 8,
    "নয়": 9, "নয়টি": 9, "নয়জন": 9, "দশ": 10, "দশটি": 10, "দশজন": 10, "এগারো": 11, "বারো": 12,
    "তেরো": 13, "চৌদ্দ": 14, "পনেরো": 15, "ষোল": 16, "সতেরো": 17, "আঠারো": 18, "উনিশ": 19, "বিশ": 20,
}
CLASSIFIERS = r"(টি|টা|টো|জন|খানা|খান|গুলো|টির|জনের)?"


def norm_text(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).replace("‌", "").replace("‍", "").replace("﻿", "")
    return re.sub(r"\s+", " ", s).strip().strip("'\"").strip()


def parse_count(ans):
    """Return an int if the answer is a count, else None."""
    a = norm_text(ans).rstrip("।.").translate(BN_DIGITS)
    a = a.replace(" ", "")
    m = re.fullmatch(r"(\d+)" + CLASSIFIERS, a)
    if m:
        return int(m.group(1))
    if a in NUM_WORDS:
        return NUM_WORDS[a]
    m = re.fullmatch(r"(.+?)" + CLASSIFIERS, a)
    if m and m.group(1) in NUM_WORDS:
        return NUM_WORDS[m.group(1)]
    return None


def answer_format(ans):
    a = norm_text(ans)
    if a in YES or a in NO:
        return "yesno"
    if parse_count(a) is not None:
        return "count"
    return "open"


def load_banglaprotha():
    rows = []
    base = RAW / "BanglaProtha"
    for split, csv, imgdir in [("compiled", "Compiled/BanglaProtha.csv", "Compiled/BanglaProtha_images"),
                               ("test", "test/test.csv", "test/test_images")]:
        df = pd.read_csv(base / csv, encoding="utf-8-sig")
        for i, r in df.iterrows():
            try:
                opts = [norm_text(o) for o in ast.literal_eval(str(r["options"]).strip() if str(r["options"]).strip().endswith("]") else str(r["options"]).strip() + "]")]
            except Exception:
                opts = None
            rows.append(dict(dataset="BanglaProtha", split=split, item_id=f"bp_{split}_{i}", image_id=r["filename"],
                             image_path=str(base / imgdir / r["filename"]), question=norm_text(r["question"]),
                             answer=norm_text(r["answer"]), options=opts, answer_format="mcq",
                             qtype="mcq", category=r["category"], level=None, caption=None))
    return rows


def load_chitrojera():
    rows = []
    base = RAW / "Chitrojera"
    for split in ["train", "valid", "test"]:
        df = pd.read_csv(base / "csvs" / f"{split}.csv", encoding="utf-8-sig")
        for i, r in df.iterrows():
            rows.append(dict(dataset="Chitrojera", split=split, item_id=f"cj_{split}_{i}", image_id=r["image_name"],
                             image_path=str(base / "images" / "images" / r["image_name"]), question=norm_text(r["Question"]),
                             answer=norm_text(r["Answer"]), options=None, answer_format=answer_format(r["Answer"]),
                             qtype=r["Category"], category=r["Category"], level=None, caption=norm_text(r["Captions"])))
    return rows


def load_medvqa():
    rows = []
    base = RAW / "MedVQA_Bn"
    for split in ["train", "test"]:
        df = pd.read_csv(base / f"{split}.csv", encoding="utf-8-sig")
        for i, r in df.iterrows():
            rows.append(dict(dataset="MedVQA_Bn", split=split, item_id=f"mv_{split}_{i}", image_id=r["image_file"],
                             image_path=str(base / "images" / r["image_file"]), question=norm_text(r["question"]),
                             answer=norm_text(r["answer"]), options=None, answer_format=answer_format(r["answer"]),
                             qtype=None, category=None, level=None, caption=None))
    return rows


def load_bayanno():
    base = RAW / "Bangla_Bayanno"
    qa = json.loads((base / "qa.json").read_text(encoding="utf-8"))
    rows = []
    for r in qa:
        # one row (qa_id 1433) has the question under "image_bn" and no image_file
        q = r.get("question_bn", r.get("image_bn"))
        f = r.get("image_file") or f"COCO_train2014_{int(r['image_id']):012d}.jpg"
        rows.append(dict(dataset="Bayanno", split="all", item_id=f"by_{r['qa_id']}", image_id=str(r["image_id"]),
                         image_path=str(base / "images" / f), question=norm_text(q),
                         answer=norm_text(r["answer_bn"]), options=None, answer_format=answer_format(r["answer_bn"]),
                         qtype=None, category=None, level=None, caption=None))
    return rows


def load_bdvqa():
    base = RAW / "BangladeshiVQA"
    rows = []
    for split in ["train", "val", "test"]:
        items = json.loads((base / "annotations" / "splits" / f"{split}.json").read_text(encoding="utf-8"))
        for i, r in enumerate(items):
            img = next((p for p in [base / "images" / f"{r['image_id']}{e}" for e in (".jpg", ".png", ".jpeg")] if p.exists()),
                       base / "images" / f"{r['image_id']}.jpg")
            rows.append(dict(dataset="BangladeshiVQA", split=split, item_id=f"bd_{split}_{i}", image_id=r["image_id"],
                             image_path=str(img), question=norm_text(r["question"]), answer=norm_text(r["answer"]),
                             options=None, answer_format=answer_format(r["answer"]), qtype=r["q_type"],
                             category=r["q_type"], level=r["level"], caption=None))
    return rows


def load_bengalivqa():
    base = RAW / "BengaliVQA Dataset"
    df = pd.read_excel(base / "Questions.xlsx")
    rows = []
    for i, r in df.iterrows():
        iid = "" if pd.isna(r["image_id"]) else str(int(r["image_id"]))
        rows.append(dict(dataset="BengaliVQA", split="all", item_id=f"bv_{i}", image_id=iid,
                         image_path=str(base / "Images" / f"{iid.zfill(12)}.jpg"), question=norm_text(r["Questions"]),
                         answer=norm_text(r["Answer"]), options=None, answer_format=answer_format(r["Answer"]),
                         qtype=None, category=None, level=None, caption=None))
    return rows


LOADERS = {"BanglaProtha": load_banglaprotha, "Chitrojera": load_chitrojera, "MedVQA_Bn": load_medvqa,
           "Bayanno": load_bayanno, "BangladeshiVQA": load_bdvqa, "BengaliVQA": load_bengalivqa}


def load_all(names=None):
    rows = []
    for n, f in LOADERS.items():
        if names is None or n in names:
            rows += f()
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_all()
    print(df.groupby(["dataset", "split"]).size().to_string())
    print(df.groupby(["dataset", "answer_format"]).size().unstack(fill_value=0).to_string())
