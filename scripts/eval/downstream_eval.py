"""Downstream check of trained models: does the script gap close on the RQ2/RQ3 benchmark set?

Items: the 1,568-item set used for RQ2 and patching (BanglaProtha test MCQ 1,000 + BangladeshiVQA
balanced yes/no 568), real image, letter-probability scoring exactly as in pilot_run.py
(same prompts, image thumbnail 768, chat template, letters A-D).

Each "run" is a training folder from adapter_train.py (or "base" for the untouched model). The base
model is loaded once; each run's weights are applied in place and the original weights restored
afterwards, so several runs are scored in one process.

Usage:
  .venv\\Scripts\\python scripts\\eval\\downstream_eval.py --runs base runs\\pilot_qwen3vl_8b_K2_bn runs\\... \\
        [--forms NAT,RULE,VAR1,ISO] [--n 0] [--model qwen3vl_8b]
Output: results/downstream/<run name>.jsonl (resumable)  and  results/downstream/report.md + report.csv
        (accuracy by form and dataset, gap NAT - form, gap closed vs base with a paired bootstrap 95% CI)
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = ROOT / "results" / "downstream"
LETTERS = ["A", "B", "C", "D"]


def run_name(r):
    return "base" if r == "base" else Path(r).name


def resolve(r):
    p = Path(r)
    return p if p.is_absolute() else ROOT / p


def changed_names(model, run):
    """Parameter names a run (and the Step-1 run it starts from) may modify."""
    names = set()
    chain = [run]
    a = json.loads((run / "args.json").read_text(encoding="utf-8"))
    if a.get("bn_run"):
        chain.append(resolve(a["bn_run"]))
    layers = set()
    for r in chain:
        ra = json.loads((r / "args.json").read_text(encoding="utf-8"))
        lo, _, hi = ra["layers"].partition("-")
        layers |= set(range(int(lo), int(hi or lo) + 1))
    for n, _ in model.named_parameters():
        if ".visual.merger." in n or ".visual.deepstack_merger_list." in n:
            names.add(n)
        for l in layers:
            if f"language_model.layers.{l}." in n:
                names.add(n)
    return names


def apply_run(model, run):
    """Load a run's weights into the model in place (merging LoRA adapters)."""
    import torch
    from peft import PeftModel

    a = json.loads((run / "args.json").read_text(encoding="utf-8"))
    dtype = next(model.parameters()).dtype

    def load_sd(path):
        sd = torch.load(path, map_location="cpu")
        own = dict(model.named_parameters())
        bad = set(sd) - set(own)
        assert not bad, f"{path.name}: names not in the model: {list(bad)[:3]}"
        with torch.no_grad():
            for k, v in sd.items():
                own[k].copy_(v.to(dtype))

    def merge(adapter_dir):
        pm = PeftModel.from_pretrained(model, str(adapter_dir))
        return pm.merge_and_unload()

    if a.get("tune", "lora") == "full":
        load_sd(run / "trained.pt")  # Step 2 files include the Step-1 weights
        return model
    if a["stage"] == "bn":
        load_sd(run / "projection.pt")
        return merge(run / "adapter")
    bn = resolve(a["bn_run"])
    ba = json.loads((bn / "args.json").read_text(encoding="utf-8"))
    if ba.get("tune", "lora") == "full":
        load_sd(bn / "trained.pt")
    else:
        load_sd(bn / "projection.pt")
        model = merge(bn / "adapter")
    return merge(run / "adapter")


def boot_ci(diffs, n_boot=2000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot)]


def rq1_items(pr, forms):
    """The RQ1 breadth items (breadth_run.build, Bayanno capped at 1,000 = 5,497 items) with the same
    prompts; forms the breadth run did not score (e.g. ISO) are built the same way."""
    import breadth_run as br
    items = br.build(1000)
    proc, F, strings = pr.load_data()
    extra = [f for f in forms if f not in items[0]["prompts"]]
    if extra:
        mcq = {x["uid"]: x for x in pr.make_items([i["uid"] for i in items if i["format"] == "mcq"],
                                                   proc, F, strings, extra)}
        yes, no = strings["হ্যাঁ"], strings["না"]
        for it in items:
            for f in extra:
                if it["format"] == "mcq":
                    it["prompts"][f] = mcq[it["uid"]]["prompts"][f]
                    continue
                q = F[it["uid"]]["forms"][f]["question"]
                if it["format"] == "yesno":
                    opts = [yes[f], no[f]] if it["yes_letter"] == "A" else [no[f], yes[f]]
                else:  # count: same digits in every form, only the question changes
                    opts = [l.split(". ", 1)[1] for l in it["prompts"]["NAT"].split("\n")[1:-1]]
                it["prompts"][f] = "\n".join([q] + [f"{L}. {o}" for L, o in zip(LETTERS, opts)] + [pr.INSTR])
    for it in items:
        it.setdefault("n_opts", 4)
    return items


def import_rq1_base(model):
    """Reuse the RQ1 base-model predictions (same prompts and scoring) instead of re-running them."""
    src = ROOT / "results" / "breadth" / f"breadth_{model}.jsonl"
    dst = OUT / "base.jsonl"
    if dst.exists() or not src.exists():
        return 0
    n = 0
    with open(dst, "w", encoding="utf-8") as fo:
        for l in open(src, encoding="utf-8"):
            x = json.loads(l)
            if x["cond"] == "RULE_LABEL":
                continue
            fo.write(json.dumps({"run": "base", "uid": x["uid"], "dataset": x["dataset"], "form": x["cond"],
                                 "gold": x["gold"], "pred": x["pred"], "p_gold": x["p_gold"],
                                 "letter_mass": x.get("mass"), "from": "rq1_breadth"}) + "\n")
            n += 1
    return n


def report(runs, forms):
    res = {}
    for r in runs:
        f = OUT / f"{run_name(r)}.jsonl"
        if f.exists():
            for l in open(f, encoding="utf-8"):
                x = json.loads(l)
                res[(run_name(r), x["uid"], x["form"])] = x
    names = [run_name(r) for r in runs]
    uids = sorted({u for (_, u, _) in res})
    ds_of = {u: x["dataset"] for (_, u, _), x in res.items()}
    sets = {"all": uids}
    for d in sorted(set(ds_of.values())):
        sets[d] = [u for u in uids if ds_of[u] == d]
    corr = lambda n, u, f: 1.0 if (n, u, f) in res and res[(n, u, f)]["pred"] == res[(n, u, f)]["gold"] else 0.0
    rows, lines = [], ["# Downstream script gap: trained models vs base\n",
                       "Accuracy in %. gap = NAT - form (points). closed = share of the base model's gap removed, "
                       "with a paired bootstrap 95% CI over items.\n"]
    for sname, us in sets.items():
        us = [u for u in us if all((n, u, f) in res for n in names for f in forms)]
        if not us:
            continue
        lines += [f"\n## {sname} (n = {len(us)})\n",
                  "| run | " + " | ".join(forms) + " | " + " | ".join(f"gap {f}" for f in forms[1:]) +
                  " | " + " | ".join(f"closed {f}" for f in forms[1:]) + " |",
                  "|---" * (1 + len(forms) + 2 * (len(forms) - 1)) + "|"]
        for n in names:
            acc = {f: 100 * sum(corr(n, u, f) for u in us) / len(us) for f in forms}
            gaps = {f: acc["NAT"] - acc[f] for f in forms[1:]}
            cl = {}
            for f in forms[1:]:
                if "base" in names and n != "base":
                    gb = [corr("base", u, "NAT") - corr("base", u, f) for u in us]
                    gr = [corr(n, u, "NAT") - corr(n, u, f) for u in us]
                    base_gap = sum(gb) / len(us)
                    if abs(base_gap) > 1e-9:
                        d = [(b - g) / base_gap for b, g in zip(gb, gr)]
                        lo, hi = boot_ci(d)
                        cl[f] = (sum(d) / len(d), lo, hi)
                rows.append({"set": sname, "run": n, "form": f, "acc_nat": round(acc["NAT"], 2),
                             "acc": round(acc[f], 2), "gap": round(gaps[f], 2),
                             "closed": round(cl[f][0], 3) if f in cl else "",
                             "closed_lo": round(cl[f][1], 3) if f in cl else "",
                             "closed_hi": round(cl[f][2], 3) if f in cl else ""})
            lines.append(f"| {n} | " + " | ".join(f"{acc[f]:.1f}" for f in forms) + " | " +
                         " | ".join(f"{gaps[f]:+.1f}" for f in forms[1:]) + " | " +
                         " | ".join((f"{100 * cl[f][0]:.0f}% [{100 * cl[f][1]:.0f}, {100 * cl[f][2]:.0f}]"
                                     if f in cl else "") for f in forms[1:]) + " |")
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    with open(OUT / "report.csv", "w", encoding="utf-8") as fo:
        fo.write("set,run,form,acc_nat,acc,gap,closed,closed_lo,closed_hi\n")
        for r in rows:
            fo.write(",".join(str(r[k]) for k in ("set", "run", "form", "acc_nat", "acc", "gap", "closed", "closed_lo", "closed_hi")) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--set", choices=["rq2", "rq1"], default="rq2",
                    help="rq2: the 1,568 RQ2/patching items; rq1: the 5,497-item RQ1 table (5 datasets, MCQ/yes-no/count)")
    ap.add_argument("--forms", default=None, help="default NAT,RULE,VAR1,ISO for rq2; NAT,RULE,BTLIT,ISO for rq1")
    ap.add_argument("--n", type=int, default=0, help="items (0 = all 1,568; else a stratified subset)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    global OUT
    if a.set == "rq1":
        OUT = ROOT / "results" / "downstream_rq1"
    forms = (a.forms or ("NAT,RULE,BTLIT,ISO" if a.set == "rq1" else "NAT,RULE,VAR1,ISO")).split(",")
    assert forms[0] == "NAT"
    keep = []
    for r in a.runs:  # skip runs that did not finish training
        if r == "base" or (resolve(r) / "summary.json").exists():
            keep.append(r)
        else:
            print(f"skipping {r}: no summary.json (training did not finish)", flush=True)
    a.runs = keep
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        return report(a.runs, forms)

    os.environ["SCRIPT_GAP_SET"] = "full"
    import pilot_run as pr
    items = rq1_items(pr, forms) if a.set == "rq1" else pr.full_items()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.n:  # stratified subset (for quick checks), proportional to each dataset's share
        rng = random.Random(2027)
        if a.set == "rq2":
            bp = [i for i in items if i["dataset"] == "BanglaProtha"]
            yn = [i for i in items if i["dataset"] != "BanglaProtha"]
            k = round(a.n * len(bp) / len(items))
            items = sorted(rng.sample(bp, k) + rng.sample(yn, a.n - k), key=lambda i: i["uid"])
        else:
            groups = {}
            for i in items:
                groups.setdefault(i["dataset"], []).append(i)
            items = sorted([x for g in groups.values()
                            for x in rng.sample(g, max(1, round(a.n * len(g) / len(items))))], key=lambda i: i["uid"])

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = json.loads((ROOT / "configs" / "models.json").read_text(encoding="utf-8"))
    path = a.model_path or cfg[a.model]["path"]
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda:0"
    dtype = torch.float32 if dev == "cpu" else torch.bfloat16
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, device_map=dev,
                                                        attn_implementation="sdpa").eval()
    tok = proc.tokenizer
    lid = {L: sorted({tok.encode(s, add_special_tokens=False)[0] for s in (L, " " + L)}) for L in LETTERS}
    images = {}

    def get_image(p):
        if p not in images:
            im = Image.open(ROOT / p).convert("RGB")
            im.thumbnail((768, 768))
            images[p] = im
        return images[p]

    @torch.no_grad()
    def score(text, image, n_opts):
        content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
        inp = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                       tokenize=True, return_dict=True, return_tensors="pt",
                                       enable_thinking=False).to(model.device)
        for k, v in inp.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inp[k] = v.to(dtype)
        logp = torch.log_softmax(model(**inp).logits[0, -1].float(), -1)
        lp = {L: torch.logsumexp(logp[lid[L]], 0).item() for L in LETTERS[:n_opts]}
        z = math.log(sum(math.exp(v) for v in lp.values()))
        return {L: math.exp(v - z) for L, v in lp.items()}, sum(math.exp(v) for v in lp.values())

    if a.set == "rq1" and "base" in a.runs:
        n_imp = import_rq1_base(a.model)
        if n_imp:
            print(f"base: imported {n_imp:,} RQ1 predictions; re-scoring 60 of them as a check", flush=True)
            got = [json.loads(l) for l in open(OUT / "base.jsonl", encoding="utf-8")]
            by = {i["uid"]: i for i in items}
            chk = random.Random(0).sample([x for x in got if x["uid"] in by], min(60, sum(x["uid"] in by for x in got)))
            diffs, agree = [], 0
            for x in chk:
                it = by[x["uid"]]
                probs, _ = score(it["prompts"][x["form"]], get_image(it["image_path"]), it["n_opts"])
                diffs.append(abs(probs[x["gold"]] - x["p_gold"]))
                agree += max(probs, key=probs.get) == x["pred"]
            print(f"  check: same prediction {agree}/{len(chk)}, max |p_gold diff| {max(diffs):.4f}", flush=True)
            if agree < len(chk) - 2 or max(diffs) > 0.02:
                (OUT / "base.jsonl").rename(OUT / "base_imported_MISMATCH.jsonl")
                print("  imported predictions do not match this scorer; base will be re-scored", flush=True)
    for r in a.runs:
        name = run_name(r)
        out = OUT / f"{name}.jsonl"
        done = set()
        if out.exists():
            done = {(x["uid"], x["form"]) for x in map(json.loads, open(out, encoding="utf-8"))}
        todo = [(it, f) for it in items for f in forms if (it["uid"], f) not in done]
        if not todo:
            print(f"{name}: already scored", flush=True)
            continue
        saved = {}
        if name != "base":
            run = resolve(r)
            own = dict(model.named_parameters())
            saved = {n: own[n].detach().clone().cpu() for n in changed_names(model, run)}
            model = apply_run(model, run)
            model.eval()
        print(f"{name}: scoring {len(todo):,} prompts", flush=True)
        t0 = time.time()
        with open(out, "a", encoding="utf-8") as fo:
            for k, (it, f) in enumerate(todo):
                probs, mass = score(it["prompts"][f], get_image(it["image_path"]), it["n_opts"])
                pred = max(probs, key=probs.get)
                fo.write(json.dumps({"run": name, "uid": it["uid"], "dataset": it["dataset"], "form": f,
                                     "gold": it["gold"], "pred": pred, "p_gold": round(probs[it["gold"]], 4),
                                     "letter_mass": round(mass, 4)}) + "\n")
                if (k + 1) % 500 == 0:
                    el = time.time() - t0
                    print(f"  {k + 1:,}/{len(todo):,}  {el / 60:.1f} min  (~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left)", flush=True)
        if saved:  # restore the base weights for the next run
            own = dict(model.named_parameters())
            with torch.no_grad():
                for n, v in saved.items():
                    own[n].copy_(v.to(own[n].dtype))
    report(a.runs, forms)


if __name__ == "__main__":
    main()
