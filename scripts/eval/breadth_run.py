"""Breadth run (RQ1 main table): every scorable eval item, every model, native vs romanized.

Formats (letter-probability scoring, as in the pilot):
  mcq     BanglaProtha test (1,000), fixed option order, answer balanced over A-D
  yesno   eval yes/no items of BangladeshiVQA, MedVQA_Bn, Chitrojera, Bayanno; 2 options, yes/no order fixed per item
  count   eval counting items of the same datasets; 4 options = the true number + 3 nearby numbers,
          ASCII digits in every form (only the question's script differs), answer balanced over A-D
Open-ended answers are not part of this run.
Conditions: NAT, RULE, BTLIT, RULE_LABEL (RULE + the "lang" hint). Real image.

Usage:  python scripts/eval/breadth_run.py --model qwen35_9b [--cap_bayanno 1000] [--dry]
Output: results/breadth/breadth_<model>.jsonl (resumable)
"""
import argparse, hashlib, json, math, random, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")
ROOT = Path(__file__).resolve().parents[2]
for p in ("tools", "eval", "analysis"):
    sys.path.insert(0, str(ROOT / "scripts" / p))
import pilot_run as pr  # noqa
from load_raw import YES, NO, parse_count, norm_text  # noqa

OUT = ROOT / "results" / "breadth"
CONDS = ["NAT", "RULE", "BTLIT", "RULE_LABEL"]
SEED = 2027


def h(u, k=""):
    return int(hashlib.md5((k + u).encode()).hexdigest(), 16)


def build(cap_bayanno):
    proc, forms, strings = pr.load_data()
    rng = random.Random(SEED)
    items = []
    # ---- MCQ: BanglaProtha test
    bp = sorted(u for u, r in proc.items() if r["role"] == "bp_test")
    for it in pr.make_items(bp, proc, forms, strings, ["NAT", "RULE", "BTLIT"]):
        it["format"] = "mcq"
        items.append(it)
    # ---- yes/no and count from the eval sets
    yes, no = strings["হ্যাঁ"], strings["না"]
    by = {}
    for u, r in proc.items():
        if r["role"] != "eval" or r["dataset"] == "BanglaProtha":
            continue
        a = norm_text(r["answer"])
        if r["answer_format"] == "yesno" and (a in YES or a in NO):
            by.setdefault((r["dataset"], "yesno"), []).append(u)
        elif r["answer_format"] == "count" and parse_count(a) is not None:
            by.setdefault((r["dataset"], "count"), []).append(u)
    for (ds, fmt), us in sorted(by.items()):
        us = sorted(us)
        if ds == "Bayanno" and len(us) > cap_bayanno:
            rng.shuffle(us)
            us = sorted(us[:cap_bayanno])
        for k, u in enumerate(us):
            r = proc[u]; F = forms[u]["forms"]
            it = {"uid": u, "dataset": ds, "format": fmt, "image_path": r["image_path"], "prompts": {}}
            if fmt == "yesno":
                is_yes = norm_text(r["answer"]) in YES
                yes_first = h(u) % 2 == 0
                it["gold"] = ("A" if yes_first else "B") if is_yes else ("B" if yes_first else "A")
                it["yes_letter"] = "A" if yes_first else "B"
                it["n_opts"] = 2
                for f in ("NAT", "RULE", "BTLIT"):
                    of = "NAT" if f == "NAT" else "RULE"  # BTLIT turns the yes word into English; keep ha/na
                    opts = [yes[of], no[of]] if yes_first else [no[of], yes[of]]
                    it["prompts"][f] = "\n".join([F[f]["question"]] + [f"{L}. {o}" for L, o in zip("AB", opts)] + [pr.INSTR])
            else:
                n = parse_count(r["answer"])
                cands = [x for x in range(max(0, n - 3), n + 6) if x != n]
                r2 = random.Random(h(u, "d"))
                r2.shuffle(cands)
                d = sorted(cands[:3])
                pos = k % 4  # balanced over A-D within each dataset
                opts = d[:pos] + [n] + d[pos:]
                it["gold"] = "ABCD"[pos]; it["n_opts"] = 4
                for f in ("NAT", "RULE", "BTLIT"):
                    it["prompts"][f] = "\n".join([F[f]["question"]] + [f"{L}. {o}" for L, o in zip("ABCD", opts)] + [pr.INSTR])
            items.append(it)
    for it in items:
        it["prompts"]["RULE_LABEL"] = pr.HINTS["lang"]["ROM"] + "\n" + it["prompts"]["RULE"]
    return items


def count_items(n_bayanno=500):
    """Counting set for RQ2/RQ3 generality checks: identical prompts to the breadth run."""
    items = [i for i in build(1000) if i["format"] == "count" and i["dataset"] in ("Bayanno", "MedVQA_Bn")]
    bay = [i for i in items if i["dataset"] == "Bayanno"]
    random.Random(SEED).shuffle(bay)
    keep = {i["uid"] for i in bay[:n_bayanno]} | {i["uid"] for i in items if i["dataset"] == "MedVQA_Bn"}
    return [i for i in items if i["uid"] in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--cap_bayanno", type=int, default=1000)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    items = build(a.cap_bayanno)
    from collections import Counter
    print("items:", len(items), dict(Counter((i["dataset"], i["format"]) for i in items)), "| passes:", len(items) * len(CONDS), flush=True)
    if a.dry:
        for fmt in ("mcq", "yesno", "count"):
            it = next(i for i in items if i["format"] == fmt)
            print(f"--- {fmt} {it['uid']} gold {it['gold']}")
            for c in CONDS:
                print(f"[{c}]\n{it['prompts'][c]}")
        return

    import torch
    from PIL import Image
    from smoke_test import MODELS, load
    quant = a.quant or MODELS[a.model]["default_quant"]
    proc, model = load(a.model, quant)
    tok = proc.tokenizer
    lid = {}
    for Lr in "ABCD":
        s_ = set()
        for s in (Lr, " " + Lr):
            t = tok.encode(s, add_special_tokens=False)
            if t:
                s_.add(t[0])
        lid[Lr] = sorted(s_)

    @torch.no_grad()
    def score(text, image, n_opts):
        content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
        inp = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt", enable_thinking=False).to(model.device)
        for k, v in inp.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inp[k] = v.to(torch.bfloat16)
        logp = torch.log_softmax(model(**inp).logits[0, -1].float(), -1)
        lp = {Lr: torch.logsumexp(logp[lid[Lr]], 0).item() for Lr in "ABCD"[:n_opts]}
        z = math.log(sum(math.exp(v) for v in lp.values()))
        return {Lr: math.exp(v - z) for Lr, v in lp.items()}, math.exp(z)

    OUT.mkdir(parents=True, exist_ok=True)
    resf = OUT / f"breadth_{a.model}.jsonl"
    done = set()
    if resf.exists():
        done = {(r["uid"], r["cond"]) for r in map(json.loads, resf.read_text(encoding="utf-8").splitlines())}
    fo = open(resf, "a", encoding="utf-8"); t0 = time.time(); n = 0
    total = len(items) * len(CONDS) - len(done)
    for ii, it in enumerate(items):
        todo = [c for c in CONDS if (it["uid"], c) not in done]
        if not todo:
            continue
        try:
            im = Image.open(ROOT / it["image_path"]).convert("RGB"); im.thumbnail((768, 768))
        except Exception as e:
            print("image error", it["uid"], e); continue
        for c in todo:
            probs, mass = score(it["prompts"][c], im, it["n_opts"])
            rec = {"model": a.model, "uid": it["uid"], "dataset": it["dataset"], "format": it["format"], "cond": c,
                   "gold": it["gold"], "pred": max(probs, key=probs.get), "p_gold": round(probs[it["gold"]], 4), "mass": round(mass, 4)}
            if it["format"] == "yesno":
                rec["yes_letter"] = it["yes_letter"]
            fo.write(json.dumps(rec) + "\n"); n += 1
        if ii % 100 == 0:
            fo.flush()
            el = time.time() - t0
            print(f"PROGRESS {n}/{total} passes  {el/60:.0f} min elapsed, about {el/max(1,n)*(total-n)/60:.0f} min left", flush=True)
    fo.close()
    print("saved", resf)


if __name__ == "__main__":
    main()
