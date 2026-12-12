"""Romanize the caption dataset: one reliable transliteration per training caption, every form
for the held-out captions, and a Bangla-word -> romanized-word alignment for the word-level loss.

Stages (run in order; run_romanize_captions.bat does all three):
  forms     CPU. NAT, RULE, VAR1-3, ISO, ISO_F for every caption, with exactly the functions
            used for the RQ1 benchmark forms (scripts/romanize/make_forms.py). Picks the pool of
            training captions to send to BTLIT.
  btlit     GPU. FabihaHaider/transliterated_nmt (same settings as make_btlit.py) on the pool
            and on all val/test captions. Resumable.
  assemble  CPU. Word-aligns BTLIT to the Bangla, keeps only faithful outputs, assigns each
            training caption one form (RULE / VAR / BTLIT by MIX), writes the final files.

Training mix (MIX): 60% RULE, 20% VAR (VAR1-3 drawn per caption), 20% faithful BTLIT.
ISO and ISO_F are never used in training: they are the unseen-style tests.
Faithful BTLIT: after a monotone word alignment against the Bangla (scored by similarity to the
rule-based romanizations of each word), at least FAITHFUL_MIN of the Bangla words have a match
and the word counts differ by at most one. This rejects outputs that translate to English.

Output (data/captions/final/):
  train_rom.jsonl  train records + rom_form, caption_rom, align [[bn_word_idx, rom_word_idx], ...]
  val_rom.jsonl, test_rom.jsonl  records + forms {RULE, VAR1, BTLIT, ISO, ISO_F} (+ btlit_faithful)
  rom_report.md    counts, BTLIT faithfulness, examples
Work files in data/captions/final/rom_work/.
Usage: .venv\\Scripts\\python scripts\\captions\\romanize_captions.py forms|btlit|assemble [--dry]
"""
import collections
import difflib
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "data" / "captions" / "final"
WORK = FINAL / "rom_work"
SEED = 2027
MIX = {"RULE": 0.6, "VAR": 0.2, "BTLIT": 0.2}
BTLIT_POOL = 100_000  # all training captions: only ~35% of BTLIT outputs are faithful (first run)
FAITHFUL_MIN = 0.9
WORD_SIM_MIN = 0.5
BN_ANY = re.compile(r"[ঀ-৿]")
DRY = "--dry" in sys.argv
OUT_DIR = FINAL  # final outputs; a scratch folder under --dry


def form_functions():
    """pre, rule, all_forms ... exactly as in make_forms.py (its top part, before the item loop)."""
    src = (ROOT / "scripts" / "romanize" / "make_forms.py").read_text(encoding="utf-8")
    src = src[: src.index("items = [json.loads")]
    ns = {"__file__": str(ROOT / "scripts" / "romanize" / "make_forms.py"), "__name__": "make_forms_defs"}
    exec(compile(src, "make_forms.py(defs)", "exec"), ns)
    return ns


def load(split):
    return [json.loads(l) for l in open(FINAL / f"{split}.jsonl", encoding="utf-8")]


def dump(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ stage 1: forms
def stage_forms():
    WORK.mkdir(parents=True, exist_ok=True)
    F = form_functions()
    out, n = {}, 0
    for split in ("train", "val", "test"):
        rows = load(split)
        if DRY:
            rows = rows[:300]
        recs = []
        for r in rows:
            s = r["caption_bn"]
            f = F["all_forms"](s)
            recs.append({"cap_id": r["cap_id"], "split": split, **f})
            n += 1
            if n % 10000 == 0:
                print(f"  forms: {n:,}", flush=True)
        out[split] = recs
        dump(WORK / f"forms_{split}.jsonl", recs)
    rng = random.Random(SEED)
    ids = sorted(r["cap_id"] for r in out["train"])
    rng.shuffle(ids)
    pool = ids[: (200 if DRY else BTLIT_POOL)]
    todo = sorted(set(pool) | {r["cap_id"] for s in ("val", "test") for r in out[s]})
    (WORK / "btlit_todo.json").write_text(json.dumps(todo), encoding="utf-8")
    left = {k: sum(bool(BN_ANY.search(r[k])) for s in out for r in out[s]) for k in ("RULE", "VAR1", "ISO_F")}
    print(f"forms done: {n:,} captions; BTLIT to run on {len(todo):,}; leftover Bangla letters: {left}")


# ------------------------------------------------------------------ stage 2: BTLIT (GPU)
def stage_btlit():
    name, bs = "FabihaHaider/transliterated_nmt", 48
    dig = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    todo = set(json.loads((WORK / "btlit_todo.json").read_text(encoding="utf-8")))
    text = {}
    for split in ("train", "val", "test"):
        for r in map(json.loads, open(WORK / f"forms_{split}.jsonl", encoding="utf-8")):
            if r["cap_id"] in todo:
                text[r["cap_id"]] = r["NAT"]
    outf = WORK / "btlit.jsonl"  # keyed by the Bangla text, so a rebuilt split reuses it safely
    done = set()
    if outf.exists():
        done = {json.loads(l)["nat"] for l in open(outf, encoding="utf-8")}
    rest = sorted({t for t in text.values() if t not in done}, key=len)
    print(f"BTLIT: {len(rest):,} texts to run ({len(done):,} cached)", flush=True)
    if not rest:
        return
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not DRY:
        sys.exit("no GPU found: run this stage on the RTX 4090 PC")
    tok = AutoTokenizer.from_pretrained(name, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        name, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    t0 = time.time()
    with open(outf, "a", encoding="utf-8", newline="\n") as f:
        for i in range(0, len(rest), bs):
            batch = rest[i:i + bs]
            enc = tok([unicodedata.normalize("NFC", t) for t in batch], return_tensors="pt",
                      padding=True, truncation=True, max_length=256).to(dev)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=256, num_beams=4)
            for c, d in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
                d = re.sub(r"\s+", " ", d.translate(dig).replace("।", ".")).strip()
                f.write(json.dumps({"nat": c, "BTLIT": d}, ensure_ascii=False) + "\n")
            f.flush()
            if (i // bs) % 50 == 0:
                el = time.time() - t0
                print(f"  {i + len(batch):,}/{len(rest):,}  {el:.0f}s  "
                      f"(~{el / (i + len(batch)) * (len(rest) - i - len(batch)) / 60:.0f} min left)", flush=True)


# ------------------------------------------------------------------ stage 3: assemble
def words(s):
    """Word tokens with their index; punctuation-only tokens are kept but never aligned."""
    return s.split()


def core(w):
    return re.sub(r"[^0-9a-zঀ-৿]", "", w.lower())


_SIM = {}


def word_sim(refs_key, h):
    k = (refs_key, h)
    if k not in _SIM:
        _SIM[k] = max(difflib.SequenceMatcher(None, r, h).ratio() for r in refs_key)
    return _SIM[k]


def align(bn_words, refs, hyp_words):
    """Monotone alignment of Bangla words to hyp words. refs[i] = rule-based romanizations of
    bn word i. Score = best difflib ratio. Returns [(i, j), ...] of matched pairs."""
    n, m = len(bn_words), len(hyp_words)
    hc = [core(w) for w in hyp_words]
    sim = [[0.0] * m for _ in range(n)]
    for i in range(n):
        rs = tuple(sorted({core(x) for x in refs[i] if core(x)}))
        for j in range(m):
            if hc[j] and rs:
                sim[i][j] = word_sim(rs, hc[j])
    # DP: maximise total similarity of matched pairs (sim >= WORD_SIM_MIN); gaps cost nothing
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, arg = D[i - 1][j], "u"
            if D[i][j - 1] > best:
                best, arg = D[i][j - 1], "l"
            s = sim[i - 1][j - 1]
            if s >= WORD_SIM_MIN and D[i - 1][j - 1] + s > best:
                best, arg = D[i - 1][j - 1] + s, "d"
            D[i][j], B[i][j] = best, arg
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        a = B[i][j]
        if a == "d":
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif a == "u":
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


_REFS = {}


def bn_word_refs(F, nat):
    """Per Bangla word: its RULE and VAR1-3 romanizations (word by word, so the index lines up)."""
    out = []
    for w in nat.split():
        if w not in _REFS:
            _REFS[w] = [F["rule"](w)] + [F["rule"](w, random.Random(F["seed_for"](w, k))) for k in (1, 2, 3)]
        out.append(_REFS[w])
    return out


def stage_assemble():
    F = form_functions()
    rng = random.Random(SEED)
    forms = {s: {r["cap_id"]: r for r in map(json.loads, open(WORK / f"forms_{s}.jsonl", encoding="utf-8"))}
             for s in ("train", "val", "test")}
    by_text = {}
    if (WORK / "btlit.jsonl").exists():
        for r in map(json.loads, open(WORK / "btlit.jsonl", encoding="utf-8")):
            by_text[r["nat"]] = r["BTLIT"]
    todo = set(json.loads((WORK / "btlit_todo.json").read_text(encoding="utf-8")))
    bt = {cid: by_text[f["NAT"]] for s in forms for cid, f in forms[s].items()
          if cid in todo and f["NAT"] in by_text}
    if len(bt) < len(todo):
        print(f"WARNING: {len(todo) - len(bt):,} captions in the BTLIT pool have no BTLIT output; run the btlit stage")

    # BTLIT faithfulness for every caption that has one
    faith, cover, al_bt = {}, [], {}
    for split in forms:
        for cid, f in forms[split].items():
            if cid not in bt:
                continue
            nat_w, hyp_w = f["NAT"].split(), bt[cid].split()
            content = [i for i, w in enumerate(nat_w) if BN_ANY.search(w)]
            pairs = align(nat_w, bn_word_refs(F, f["NAT"]), hyp_w)
            c = sum(1 for i, _ in pairs if i in set(content)) / max(1, len(content))
            ok = c >= FAITHFUL_MIN and abs(len(hyp_w) - len(nat_w)) <= 1
            faith[cid] = ok
            cover.append(c)
            al_bt[cid] = pairs

    # word alignment for RULE/VAR: the romanizer maps word to word, so i -> i when counts match
    def align_same(nat, rom):
        a, b = nat.split(), rom.split()
        if len(a) == len(b):
            return [(i, i) for i, w in enumerate(a) if BN_ANY.search(w)]
        return align(a, bn_word_refs(F, nat), b)

    # assignment for train
    train = load("train")
    if DRY:
        train = [r for r in train if r["cap_id"] in forms["train"]]
    ids = [r["cap_id"] for r in train]
    n = len(ids)
    want = {k: round(v * n) for k, v in MIX.items()}
    want["RULE"] = n - want["VAR"] - want["BTLIT"]
    ok_bt = [c for c in ids if faith.get(c)]
    rng.shuffle(ok_bt)
    pick_bt = set(ok_bt[: want["BTLIT"]])
    if len(pick_bt) < want["BTLIT"]:
        print(f"WARNING: only {len(pick_bt):,} faithful BTLIT captions for {want['BTLIT']:,}; "
              f"the shortfall goes to RULE. Raise BTLIT_POOL and re-run btlit to fill it.")
    rest = [c for c in ids if c not in pick_bt]
    rng.shuffle(rest)
    n_var = want["VAR"]
    pick_var = set(rest[:n_var])
    out_train = []
    for r in train:
        cid, f = r["cap_id"], forms["train"][r["cap_id"]]
        if cid in pick_bt:
            form, text, al = "BTLIT", bt[cid], al_bt[cid]
        elif cid in pick_var:
            form = f"VAR{rng.randint(1, 3)}"
            text = f[form]
            al = align_same(f["NAT"], text)
        else:
            form, text = "RULE", f["RULE"]
            al = align_same(f["NAT"], text)
        out_train.append(dict(r, rom_form=form, caption_rom=text, align=[list(p) for p in al]))
    dump(OUT_DIR / "train_rom.jsonl", out_train)

    held = {}
    for split in ("val", "test"):
        rows = [r for r in load(split) if r["cap_id"] in forms[split]]
        recs = []
        for r in rows:
            f = forms[split][r["cap_id"]]
            fm = {k: f[k] for k in ("RULE", "VAR1", "ISO", "ISO_F")}
            if r["cap_id"] in bt:
                fm["BTLIT"] = bt[r["cap_id"]]
            recs.append(dict(r, forms=fm, btlit_faithful=faith.get(r["cap_id"])))
        held[split] = recs
        dump(OUT_DIR / f"{split}_rom.jsonl", recs)

    # report
    cnt = collections.Counter(r["rom_form"][:3] if r["rom_form"].startswith("VAR") else r["rom_form"] for r in out_train)
    tr_bt = [c for c in ids if c in faith]
    rep = ["# Caption romanization report\n",
           f"Training captions: {n:,}. Forms: " + ", ".join(f"{k} {v:,} ({v / n:.1%})" for k, v in cnt.most_common()) + ".\n",
           f"BTLIT run on {len(tr_bt):,} training captions: {sum(faith[c] for c in tr_bt):,} faithful "
           f"({sum(faith[c] for c in tr_bt) / max(1, len(tr_bt)):.1%}); val/test: "
           + ", ".join(f"{s} {sum(bool(r['btlit_faithful']) for r in held[s]):,}/{len(held[s]):,} faithful" for s in held) + ".",
           f"Faithful = at least {FAITHFUL_MIN:.0%} of Bangla words matched in a monotone word alignment "
           f"(word similarity >= {WORD_SIM_MIN}) and word counts within one.\n"]
    if cover:
        qs = sorted(cover)
        rep.append("Matched-word share over BTLIT outputs: " + ", ".join(
            f"p{q} {qs[min(len(qs) - 1, int(q / 100 * len(qs)))]:.2f}" for q in (10, 25, 50, 75, 90)) + "\n")
    al_cov = [len(r["align"]) / max(1, sum(bool(BN_ANY.search(w)) for w in r["caption_bn"].split())) for r in out_train]
    rep.append(f"Word alignment coverage in train (aligned / Bangla words): mean {sum(al_cov) / max(1, len(al_cov)):.3f}, "
               f"captions below 0.9: {sum(c < 0.9 for c in al_cov):,}.\n")
    rep.append("## Examples\n")
    ex_rng = random.Random(1)
    for form in ("RULE", "VAR", "BTLIT"):
        S = [r for r in out_train if r["rom_form"].startswith(form)]
        for r in ex_rng.sample(S, min(3, len(S))):
            rep.append(f"- **{r['rom_form']}** {r['caption_bn']}  \n  → {r['caption_rom']}")
    bad = [c for c in tr_bt if not faith[c]]
    rep.append("\n## Rejected BTLIT outputs (sample)\n")
    for c in ex_rng.sample(bad, min(6, len(bad))):
        rep.append(f"- {forms['train'][c]['NAT']}  \n  → {bt[c]}")
    txt = "\n".join(rep)
    (OUT_DIR / "rom_report.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    stage = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    if DRY:  # reads the real splits, writes everything to a scratch folder
        WORK = FINAL / "rom_work_dry"
        OUT_DIR = WORK
    {"forms": stage_forms, "btlit": stage_btlit, "assemble": stage_assemble}[stage]()
