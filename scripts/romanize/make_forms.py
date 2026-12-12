"""Generate the rule-based input forms for every processed item.

Forms written here:  NAT, ISO, ISO_F, RULE, VAR1, VAR2, VAR3
(BTLIT is generated on the GPU by scripts/romanize/make_btlit.py; LLM and ENG come later.)

  NAT     native Bangla script, unchanged
  ISO     ISO 15919 with diacritics (Aksharamukha)
  ISO_F   ISO with diacritics stripped (plain ASCII)
  RULE    bnrom.py canonical informal romanization
  VAR1-3  bnrom.py sampled spelling variants (BanglaTLit-weighted), seeds fixed per string

Bangla digits become ASCII digits in every romanized form; the danda becomes '.'.
Latin letters, digits and punctuation pass through untouched.

Input : data/processed/items.jsonl
Output: data/romanized/strings.jsonl   one row per unique string with all forms
        data/romanized/items_forms.jsonl   items with q/options/answer in every form
        data/romanized/forms_report.json   checks (leftover Bangla, empty, collapsed options)
"""
import hashlib, json, random, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import bnrom  # noqa
from aksharamukha import transliterate as T

IN = ROOT / "data" / "processed" / "items.jsonl"
OUT = ROOT / "data" / "romanized"
OUT.mkdir(parents=True, exist_ok=True)

DIG = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BN_RUN = re.compile(r"[ঀ-৿]+")
BN_ANY = re.compile(r"[ঀ-৿।॥]")
FORMS = ["NAT", "ISO", "ISO_F", "RULE", "VAR1", "VAR2", "VAR3"]


def pre(s):
    s = unicodedata.normalize("NFC", s).replace("‌", "").replace("‍", "")
    return s.translate(DIG).replace("।", ".").replace("॥", ".")


def strip_marks(s):
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    # letters that survive NFD stripping in ISO 15919 output
    return s.replace("ṅ", "n").replace("ñ", "n").replace("ṭ", "t").replace("ḍ", "d").replace("ṇ", "n") \
            .replace("ś", "sh").replace("ṣ", "sh").replace("ṛ", "r").replace("ṁ", "m").replace("ḥ", "h") \
            .replace("ẏ", "y").replace("ṝ", "r").replace("ḷ", "l").replace("ʼ", "'")


def fix_for_rule(s):
    # bnrom.py does not cover initial 'অ্যা' (loanwords) or the nukta জ়
    s = s.replace("অ্যা", "আ").replace("অ্য", "অ").replace("জ়", "য")
    return unicodedata.normalize("NFC", s)


def rule(s, rng=None):
    s = fix_for_rule(s)
    return BN_RUN.sub(lambda m: bnrom.romanize(m.group(0), rng), pre(s))


def seed_for(s, k):
    return int(hashlib.md5(f"{k}|{s}".encode()).hexdigest()[:8], 16)


def all_forms(s):
    p = pre(s)
    iso = T.process("Bengali", "ISO", p) if BN_ANY.search(s) else p
    out = {"NAT": s, "ISO": iso, "ISO_F": strip_marks(iso), "RULE": rule(s)}
    for k in (1, 2, 3):
        out[f"VAR{k}"] = rule(s, random.Random(seed_for(s, k)))
    return {k: re.sub(r"\s+", " ", v).strip() for k, v in out.items()}


items = [json.loads(l) for l in IN.read_text(encoding="utf-8").splitlines()]
strings = set()
for it in items:
    strings.add(it["question"])
    strings.add(it["answer"])
    for o in it.get("options") or []:
        strings.add(o)
strings.discard(None)
strings = sorted(strings)
print("unique strings:", len(strings), flush=True)

table = {}
for i, s in enumerate(strings):
    table[s] = all_forms(s)
    if i % 2000 == 0:
        print(i, flush=True)

with open(OUT / "strings.jsonl", "w", encoding="utf-8") as f:
    for s in strings:
        f.write(json.dumps({"text": s, **table[s]}, ensure_ascii=False) + "\n")

rep = {"unique_strings": len(strings), "leftover_bangla": {}, "empty": {}, "options_collapsed_items": {}, "answer_not_in_options": {}}
for form in FORMS[1:]:
    rep["leftover_bangla"][form] = sum(1 for s in strings if BN_ANY.search(table[s][form]))
    rep["empty"][form] = sum(1 for s in strings if not table[s][form])

with open(OUT / "items_forms.jsonl", "w", encoding="utf-8") as f:
    coll = {k: 0 for k in FORMS}
    for it in items:
        row = {"uid": it["uid"], "role": it["role"], "dataset": it["dataset"], "answer_format": it["answer_format"],
               "answer_letter": it.get("answer_letter"), "image_path": it["image_path"], "group": it["group"], "forms": {}}
        for form in FORMS:
            q = table[it["question"]][form]
            a = table[it["answer"]][form]
            o = [table[x][form] for x in (it.get("options") or [])] or None
            if o and len(set(o)) < len(o):
                coll[form] += 1
            row["forms"][form] = {"question": q, "options": o, "answer": a}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
rep["options_collapsed_items"] = coll
(OUT / "forms_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=1))
