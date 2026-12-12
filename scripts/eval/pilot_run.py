"""Pilot run for Script Gap: accuracy by input form and image condition, plus a quick layer-similarity check.

Items: 100 BanglaProtha (bp_dev, MCQ) + 100 BangladeshiVQA balanced yes/no (shown as a 2-option letter MCQ,
yes/no order randomized per item). Scoring is letter probability, same as the smoke test.

Forms:  NAT ISO ISO_F RULE VAR1 BTLIT  +  RULE_Q (question romanized, options native)  +  RULE_O (options romanized)
Images: real | blank (grey, same size as the real picture) | none
Layer check: last-token hidden state of each form vs. the NAT form of the same item, at every layer,
             and vs. the NAT form of a different item (control).

Usage:  python scripts/eval/pilot_run.py --model gemma4_12b [--n 100] [--dry]
Output: results/pilot/pilot_<model>.jsonl (resumable)
"""
import argparse, hashlib, json, math, random, sys, time, unicodedata, warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

FORMS = ["NAT", "ISO", "ISO_F", "RULE", "VAR1", "BTLIT", "RULE_Q", "RULE_O"]
IMGS = ["real", "blank", "none"]
LETTERS = ["A", "B", "C", "D"]
INSTR = "Answer with only the letter of the correct option."
RAW = ROOT


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]


HINTS = {
    "none": {"NAT": "", "ROM": ""},
    # language label only
    "lang": {"NAT": "The question and options below are in Bangla.",
             "ROM": "The question and options below are in Bangla, written in Latin letters (romanized Bangla)."},
    # label plus an instruction to read it as Bangla
    "read": {"NAT": "The question and options below are in Bangla. Read them carefully as Bangla before answering.",
             "ROM": "The question and options below are in Bangla, written in Latin letters (romanized Bangla). "
                    "Read them as Bangla words, as if written in Bangla script, before answering."},
}


def load_data():
    proc = {r["uid"]: r for r in load_jsonl(ROOT / "data" / "processed" / "items.jsonl")}
    forms = {r["uid"]: r for r in load_jsonl(ROOT / "data" / "romanized" / "items_forms.jsonl")}
    strings = {r["text"]: r for r in load_jsonl(ROOT / "data" / "romanized" / "strings.jsonl")}
    return proc, forms, strings


def make_items(uids, proc, forms, strings, form_list=None):
    """Prompts for the given item ids, in every form. Used by the pilot and the steering pilot."""
    form_list = form_list or FORMS
    yes, no = strings["হ্যাঁ"], strings["না"]

    def fm(f, uid):
        F = forms[uid]["forms"]
        if f == "RULE_Q":
            return F["RULE"]["question"], F["NAT"]["options"]
        if f == "RULE_O":
            return F["NAT"]["question"], F["RULE"]["options"]
        return F[f]["question"], F[f]["options"]

    items = []
    for u in uids:
        p = proc[u]
        it = {"uid": u, "dataset": p["dataset"], "image_path": p["image_path"], "gold": p["answer_letter"],
              "faithful": forms[u].get("btlit_fidelity", {}).get("faithful"), "prompts": {}}
        if p["dataset"] == "BanglaProtha":
            for f in form_list:
                q, o = fm(f, u)
                it["prompts"][f] = "\n".join([q] + [f"{L}. {x}" for L, x in zip(LETTERS, o)] + [INSTR])
        else:
            yes_first = int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 == 0
            it["gold"] = ("A" if yes_first else "B") if p["answer"] == "হ্যাঁ" else ("B" if yes_first else "A")
            it["yes_letter"] = "A" if yes_first else "B"
            for f in form_list:
                q = forms[u]["forms"]["RULE" if f == "RULE_Q" else "NAT" if f == "RULE_O" else f]["question"]
                # BTLIT turns the yes word into English ("yeah"); keep the yes/no options as plain romanized
                # words for BTLIT so only the question differs in that condition
                form_for_opts = "RULE" if f in ("RULE_O", "RULE", "BTLIT") else "NAT" if f in ("NAT", "RULE_Q") else f
                yw, nw = yes[form_for_opts], no[form_for_opts]
                opts = [yw, nw] if yes_first else [nw, yw]
                it["prompts"][f] = "\n".join([q] + [f"{L}. {x}" for L, x in zip(LETTERS, opts)] + [INSTR])
        it["n_opts"] = 4 if p["dataset"] == "BanglaProtha" else 2
        items.append(it)
    return items


SET = __import__("os").environ.get("SCRIPT_GAP_SET", "")
FULL = SET == "full"
COUNT = SET == "count"


def full_items():
    """RQ2/RQ3 full-scale set: BanglaProtha test (1,000) + balanced BangladeshiVQA yes/no (568)."""
    proc, forms, strings = load_data()
    uids = sorted(u for u, r in proc.items() if r["role"] == "bp_test") + \
        sorted(u for u, r in proc.items() if r["role"] == "yesno_bal" and r["dataset"] == "BangladeshiVQA")
    return make_items(uids, proc, forms, strings)


def build_items(n):
    proc, forms, strings = load_data()
    rng = random.Random(2027)
    # exactly n/4 items per gold letter, so letter bias cannot move the absolute accuracies
    bp = []
    for L in LETTERS:
        us = [u for u, r in proc.items() if r["role"] == "bp_dev" and r["answer_letter"] == L]
        rng.shuffle(us)
        bp += us[: n // 4]
    bp = sorted(bp)
    yn = [u for u, r in proc.items() if r["role"] == "yesno_bal" and r["dataset"] == "BangladeshiVQA"]
    ys = [u for u in yn if proc[u]["answer"] == "হ্যাঁ"]
    ns = [u for u in yn if proc[u]["answer"] == "না"]
    rng.shuffle(ys); rng.shuffle(ns)
    yn = sorted(ys[: n // 2] + ns[: n // 2])
    return make_items(bp + yn, proc, forms, strings)


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--imgs", default="real,blank,none")
    ap.add_argument("--tag", default="")
    ap.add_argument("--forms", default=",".join(FORMS))
    ap.add_argument("--hint", default="none", choices=list(HINTS))
    ap.add_argument("--vectors", action="store_true", help="save pooled hidden states of every layer (fp16) for the layer analysis; starts fresh")
    ap.add_argument("--dry", action="store_true", help="build and print the prompts, no model")
    a = ap.parse_args()
    items = build_items(a.n)
    forms_run = a.forms.split(",")
    if a.hint != "none":
        for it in items:
            for f in list(it["prompts"]):
                h = HINTS[a.hint]["NAT" if f == "NAT" else "ROM"]
                it["prompts"][f] = h + "\n" + it["prompts"][f]
    if a.dry:
        for it in (items[0], items[-1]):
            print(it["uid"], it["gold"], it["image_path"])
            for f in FORMS:
                print(f"--- {f}\n{it['prompts'][f]}")
        print(len(items), "items;", len(items) * len(FORMS) * len(IMGS), "forward passes")
        return

    import torch
    from PIL import Image
    from smoke_test import MODELS, load  # reuse the verified loader

    quant = a.quant or MODELS[a.model]["default_quant"]
    proc, model = load(a.model, quant)
    tok = proc.tokenizer
    lid = {}
    for L in LETTERS:
        ids = set()
        for s in (L, " " + L):
            t = tok.encode(s, add_special_tokens=False)
            if t:
                ids.add(t[0])
        lid[L] = sorted(ids)

    out = ROOT / "results" / "pilot" / f"pilot_{a.model}{a.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    vecs = {}  # form -> {uid: [L+1, H] fp16}
    if a.vectors and out.exists():
        out.rename(out.with_suffix(f".old{int(time.time())}.jsonl"))
    if out.exists():
        for r in load_jsonl(out):
            done.add((r["uid"], r["form"], r["img"]))

    def get_image(path, kind):
        if kind == "none":
            return None
        im = Image.open(ROOT / path).convert("RGB")
        im.thumbnail((768, 768))
        return im if kind == "real" else Image.new("RGB", im.size, (128, 128, 128))

    @torch.no_grad()
    def run(text, image, n_opts):
        content_text = text.rsplit("\n", 1)[0]
        n_c = len(tok.encode(content_text, add_special_tokens=False))
        instr_ids = tok.encode(INSTR, add_special_tokens=False)[:3]
        content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": text}]
        inp = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                       tokenize=True, return_dict=True, return_tensors="pt",
                                       enable_thinking=False).to(model.device)
        for k, v in inp.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inp[k] = v.to(torch.bfloat16)
        o = model(**inp, output_hidden_states=True)
        logp = torch.log_softmax(o.logits[0, -1].float(), -1)
        Ls = LETTERS[:n_opts]
        lp = {L: torch.logsumexp(logp[lid[L]], 0).item() for L in Ls}
        z = math.log(sum(math.exp(v) for v in lp.values()))
        probs = {L: math.exp(v - z) for L, v in lp.items()}
        mass = sum(math.exp(v) for v in lp.values())
        hs = torch.stack([h[0, -1].float().cpu() for h in o.hidden_states])  # [L+1, H]
        ids = inp["input_ids"][0].tolist()
        end = None
        for i in range(len(ids) - len(instr_ids), -1, -1):  # last occurrence of the instruction
            if ids[i:i + len(instr_ids)] == instr_ids:
                end = i
                break
        if end is None:
            end = len(ids) - 5
        while end > 0 and tok.decode([ids[end - 1]]).strip() == "":  # newline token before the instruction
            end -= 1
        st = max(0, end - n_c)
        span_ok = unicodedata.normalize("NFC", tok.decode(ids[st:end]).strip()) == unicodedata.normalize("NFC", content_text.strip())
        pooled = torch.stack([h[0, st:end].float().mean(0).cpu() for h in o.hidden_states])  # [L+1, H]
        return probs, mass, (hs, pooled, span_ok), int(inp["input_ids"].shape[1])

    nat_hs = {}
    prev_uid = None
    t0 = time.time(); n_done = 0
    with open(out, "a", encoding="utf-8") as fo:
        for idx, it in enumerate(items):
            for img in a.imgs.split(","):
                for f in forms_run:  # NAT first, so its hidden states exist for the comparison
                    key = (it["uid"], f, img)
                    if key in done:
                        continue
                    image = get_image(it["image_path"], img)
                    t1 = time.time()
                    probs, mass, hs, ntok = run(it["prompts"][f], image, it["n_opts"])
                    rec = {"model": a.model, "uid": it["uid"], "dataset": it["dataset"], "form": f, "img": img,
                           "gold": it["gold"], "pred": max(probs, key=probs.get), "probs": {k: round(v, 4) for k, v in probs.items()},
                           "letter_mass": round(mass, 4), "n_tokens": ntok, "sec": round(time.time() - t1, 3),
                           "faithful": it["faithful"]}
                    hs_last, hs_pool, span_ok = hs
                    rec["span_ok"] = span_ok
                    if a.vectors:
                        vecs.setdefault(f"{f}|{img}", {})[it["uid"]] = hs_pool.half().numpy()
                    if f == "NAT":
                        nat_hs[(it["uid"], img)] = (hs_last, hs_pool)
                    elif (it["uid"], img) in nat_hs:
                        bl, bp_ = nat_hs[(it["uid"], img)]
                        nL = hs_last.shape[0]
                        rec["cos_same"] = [round(cos(bl[l], hs_last[l]), 4) for l in range(nL)]
                        rec["cosp_same"] = [round(cos(bp_[l], hs_pool[l]), 4) for l in range(nL)]
                        if prev_uid and (prev_uid, img) in nat_hs:
                            rl, rp = nat_hs[(prev_uid, img)]
                            rec["cos_ctrl"] = [round(cos(rl[l], hs_last[l]), 4) for l in range(nL)]
                            rec["cosp_ctrl"] = [round(cos(rp[l], hs_pool[l]), 4) for l in range(nL)]
                    fo.write(json.dumps(rec) + "\n"); fo.flush()
                    n_done += 1
            prev_uid = it["uid"]
            if idx % 5 == 0:
                print(f"PROGRESS item {idx+1}/{len(items)}  {n_done} passes  {time.time()-t0:.0f}s", flush=True)
    if a.vectors:
        import numpy as np
        vp = out.with_suffix(".vectors.npz")
        arrs = {}
        for k, d in vecs.items():
            uids = sorted(d)
            arrs[k] = np.stack([d[u] for u in uids])
            arrs[k + "|uids"] = np.array(uids)
        np.savez(vp, **arrs)
        print("saved vectors", vp)
    print("saved", out)


if __name__ == "__main__":
    main()
