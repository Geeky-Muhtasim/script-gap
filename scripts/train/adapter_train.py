"""Early-layer training on the paired caption data (mentor's methodology, Section 5).

Step 1  --stage bn   Bangla captioning loss on (I, b). Trains the chosen LM decoder layers plus
                     the vision-to-LM projection (merger and DeepStack mergers). Output: the
                     "Bangla model".
Step 2  --stage rom  Starts from the Bangla model (projection frozen) and trains the chosen layers
                     again with
                        L = L_rm + alpha * L_align
                     L_rm    captioning loss on (I, r): romanized instruction, romanized caption
                     L_align sent: mean over the trained layers of || u_s - u_t ||^2, where u is the
                             unit-normalised mean of caption-token hidden states, student on (I, r),
                             frozen Bangla model on (I, b)  (= 2 - 2 cos)
                             word: the same per aligned word pair (Bangla word i <-> romanized word j),
                             each word pooled over its own tokens
                             none: alpha = 0 ablation
                     --beta > 0 adds beta * L_bn, Bangla captioning on (I, b) by the model being
                     trained, so Bangla does not erode (pilot 1 lost 2 to 4 points without it)
--tune full (default) trains every weight of the chosen layers (fp32 master copy, bf16 matmuls,
8-bit Adam states). The frozen Bangla reference keeps a bf16 copy of only those layers and swaps
them in for its pass. --tune lora trains low-rank adapters instead (needed when many layers of an
8B model must fit on 24 GB); the reference is then the same weights with the adapter off.

Layers: --layers "0-1" (K = 2, the first two decoder layers), "0-8", or a late control "24-25".
Evaluation (before and after): captioning NLL on held-out captions in Bangla and in each
romanized form, and per-layer cosine between the romanized run and the Bangla reference.

Usage (examples; see run_adapter_pilot.bat):
  .venv\\Scripts\\python scripts\\train\\adapter_train.py --stage bn  --layers 0-1 --n 1000 --out runs\\pilot_bn
  .venv\\Scripts\\python scripts\\train\\adapter_train.py --stage rom --layers 0-1 --align sent --alpha 1 --bn-run runs\\pilot_bn --n 1000 --out runs\\pilot_rom
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "captions" / "final"
INSTR = {"bn": "ছবিটি এক বাক্যে বর্ণনা করো।", "rom": "Chobiti ek bakke bornona koro."}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_layers(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


# ------------------------------------------------------------------ data
class Captions(torch.utils.data.Dataset):
    """Each item: image, and the (instruction, caption, word alignment) pairs the stage needs."""

    def __init__(self, rows, max_side, root=None):
        self.rows, self.max_side, self.root = rows, max_side, root or ROOT

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r["image_path"]).convert("RGB")
        s = self.max_side / max(img.size)
        if s < 1:
            img = img.resize((max(32, round(img.width * s)), max(32, round(img.height * s))), Image.BICUBIC)
        return img, r


class Encoder:
    """Builds input ids = chat prompt (with image) + caption tokens + <|im_end|>, so the caption's
    token positions and each caption word's tokens are known exactly."""

    def __init__(self, proc):
        self.proc, self.tok = proc, proc.tokenizer
        self.end = self.tok("<|im_end|>\n", add_special_tokens=False)["input_ids"]

    def one(self, img, instr, caption):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instr}]}]
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = self.proc(text=[prompt], images=[img], return_tensors="pt")
        p_ids = enc["input_ids"][0].tolist()
        cap = self.tok(caption, add_special_tokens=False, return_offsets_mapping=True)
        c_ids = cap["input_ids"]
        # word spans: token t belongs to the word containing its last character
        spans, pos = [], 0
        for w in caption.split(" "):
            if w:
                spans.append((pos, pos + len(w)))
            pos += len(w) + 1
        w_tok = [[] for _ in spans]
        for t, (a, b) in enumerate(cap["offset_mapping"]):
            if b <= a:
                continue
            ch = b - 1
            for k, (ws, we) in enumerate(spans):
                if ws <= ch < we:
                    w_tok[k].append(len(p_ids) + t)
                    break
        ids = p_ids + c_ids + self.end
        # image-token markers for M-RoPE (prompt part from the processor; caption tokens are text)
        mm = enc["mm_token_type_ids"][0].tolist() + [0] * (len(c_ids) + len(self.end))
        labels = [-100] * len(p_ids) + c_ids + self.end[:1] + [-100] * (len(self.end) - 1)
        return {"ids": ids, "mm": mm, "labels": labels, "pix": enc["pixel_values"], "grid": enc["image_grid_thw"],
                "cap": (len(p_ids), len(c_ids)), "words": w_tok}

    def batch(self, items):
        n = max(len(x["ids"]) for x in items)
        pad = self.tok.pad_token_id
        ids = torch.full((len(items), n), pad, dtype=torch.long)
        lab = torch.full((len(items), n), -100, dtype=torch.long)
        att = torch.zeros((len(items), n), dtype=torch.long)
        mm = torch.zeros((len(items), n), dtype=torch.long)
        for i, x in enumerate(items):
            L = len(x["ids"])
            ids[i, :L] = torch.tensor(x["ids"])
            mm[i, :L] = torch.tensor(x["mm"])
            lab[i, :L] = torch.tensor(x["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att, "mm_token_type_ids": mm,
                "pixel_values": torch.cat([x["pix"] for x in items]),
                "image_grid_thw": torch.cat([x["grid"] for x in items]),
                "cap": [x["cap"] for x in items], "words": [x["words"] for x in items]}


class Collate:
    """Runs in the DataLoader workers: encodes the student view and, for --stage rom, the
    Bangla reference view of the same image."""

    def __init__(self, proc, stage):
        self.enc, self.stage = Encoder(proc), stage

    def __call__(self, batch):
        if self.stage == "bn":
            return {"main": self.enc.batch([self.enc.one(img, INSTR["bn"], r["caption_bn"]) for img, r in batch])}
        stu = self.enc.batch([self.enc.one(img, INSTR["rom"], r["caption_rom"]) for img, r in batch])
        ref = self.enc.batch([self.enc.one(img, INSTR["bn"], r["caption_bn"]) for img, r in batch])
        return {"main": stu, "ref": ref, "align": [r.get("align", []) for _, r in batch]}


# ------------------------------------------------------------------ model
def load_model(a):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = json.loads((ROOT / "configs" / "models.json").read_text(encoding="utf-8"))
    path = a.model_path or cfg[a.model]["path"]
    dev = "cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu"
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, device_map=dev, attn_implementation="sdpa")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    return proc, model, dev


def projection_params(model):
    """Vision-to-LM projection: the patch merger and the DeepStack mergers (Qwen3-VL)."""
    return {n: p for n, p in model.named_parameters()
            if ".visual.merger." in n or ".visual.deepstack_merger_list." in n}


def decoder_layers(model):
    return model.model.language_model.layers


def lora_config(a, layers):
    from peft import LoraConfig

    rx = r"model\.language_model\.layers\.(" + "|".join(map(str, layers)) + r")\.(self_attn|mlp)\.(" + \
         "|".join(LORA_TARGETS) + ")"
    return LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules=rx, bias="none")


class Capture:
    """Forward hooks that keep the output hidden states of chosen decoder layers; can stop the
    forward pass after the last one (for the frozen reference, which needs nothing later)."""

    class Stop(Exception):
        pass

    def __init__(self, layers_mod, idx, extra=None):
        self.idx, self.out, self.stop_after = sorted(idx), {}, None
        self.h = [layers_mod[i].register_forward_hook(self._mk(i)) for i in self.idx]
        self.h += [m.register_forward_hook(self._mk(i)) for i, m in (extra or {}).items()]

    def _mk(self, i):
        def hook(mod, inp, out):
            self.out[i] = out[0] if isinstance(out, tuple) else out
            if self.stop_after is not None and i == self.stop_after:
                raise Capture.Stop()
        return hook

    def remove(self):
        for h in self.h:
            h.remove()


def to_dev(b, dev, dtype):
    out = {k: b[k].to(dev) for k in ("input_ids", "attention_mask", "mm_token_type_ids", "labels", "image_grid_thw")}
    out["pixel_values"] = b["pixel_values"].to(dev, dtype)
    return out


def sent_pool(h, caps):
    v = torch.stack([h[i, s:s + n].float().mean(0) for i, (s, n) in enumerate(caps)])
    return torch.nn.functional.normalize(v, dim=-1)


def word_pool(h, spans):
    return torch.nn.functional.normalize(torch.stack([h[spans].float().mean(0)]), dim=-1)[0]


def align_loss(cs, cr, stu_b, ref_b, aligns, mode):
    """cs/cr: {layer: hidden states} of student and reference. Squared distance of unit vectors."""
    losses = []
    for l in cs:
        if mode == "sent":
            us, ur = sent_pool(cs[l], stu_b["cap"]), sent_pool(cr[l], ref_b["cap"])
            losses.append(((us - ur) ** 2).sum(-1).mean())
        else:
            per = []
            for b, pairs in enumerate(aligns):
                for i, j in pairs:
                    tr, ts = ref_b["words"][b][i], stu_b["words"][b][j]
                    if tr and ts:
                        d = word_pool(cs[l][b], ts) - word_pool(cr[l][b], tr)
                        per.append((d ** 2).sum())
            if per:
                losses.append(torch.stack(per).mean())
    return torch.stack(losses).mean() if losses else torch.zeros((), device=next(iter(cs.values())).device)


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(a, model, proc, dev, dtype, rows, ref_ctx, n_layers, autocast):
    """Captioning NLL per token in each script, and per-layer cosine between the romanized run
    (current model) and the Bangla reference (ref_ctx: the frozen Bangla model, or the current
    model itself in Step 1)."""
    enc = Encoder(proc)
    model.eval()
    res = {"nll": {}, "cos": {}}
    forms = ["NAT", "RULE", "VAR1", "BTLIT", "ISO", "ISO_F"]
    sums = {f: [0.0, 0] for f in forms}
    cos_sum = {f: [0.0] * (n_layers + 1) for f in forms if f != "NAT"}
    cos_n = {f: 0 for f in cos_sum}
    ds = Captions(rows, a.max_side, a.droot)
    for k in range(len(ds)):
        img, r = ds[k]
        views = {"NAT": (INSTR["bn"], r["caption_bn"])}
        for f in forms[1:]:
            if r["forms"].get(f) and (f != "BTLIT" or r.get("btlit_faithful")):
                views[f] = (INSTR["rom"], r["forms"][f])
        pooled = {}
        for f, (ins, cap) in views.items():
            b = enc.batch([enc.one(img, ins, cap)])
            x = to_dev(b, dev, dtype)
            with autocast():
                out = model(**x, output_hidden_states=True)  # current model: NLL in every script
            lab = x["labels"][:, 1:]
            lp = torch.nn.functional.cross_entropy(out.logits[:, :-1].float().transpose(1, 2), lab,
                                                   ignore_index=-100, reduction="sum")
            sums[f][0] += lp.item()
            sums[f][1] += (lab != -100).sum().item()
            pooled[f] = [sent_pool(h, b["cap"])[0] for h in out.hidden_states]
            if f == "NAT" and ref_ctx is not _null:  # Step 2: Bangla reference = frozen Bangla model
                with ref_ctx(), autocast():
                    ro = model(**x, output_hidden_states=True)
                pooled["REF"] = [sent_pool(h, b["cap"])[0] for h in ro.hidden_states]
        ref = pooled.get("REF", pooled["NAT"])
        for f in pooled:
            if f in ("NAT", "REF"):
                continue
            for l in range(n_layers + 1):
                cos_sum[f][l] += float((pooled[f][l] * ref[l]).sum())
            cos_n[f] += 1
    for f in forms:
        if sums[f][1]:
            res["nll"][f] = round(sums[f][0] / sums[f][1], 4)
    for f in cos_sum:
        if cos_n[f]:
            res["cos"][f] = [round(c / cos_n[f], 4) for c in cos_sum[f]]
    res["n"] = len(rows)
    model.train()
    return res


def _cast_out(out, dtype):
    if isinstance(out, tuple):
        return (out[0].to(dtype),) + tuple(out[1:])
    return out.to(dtype)


class SwapLayers:
    """Reference pass with the frozen Bangla weights of the trained layers: swaps the tensors
    behind each parameter (no copy) and swaps them back on exit. The modules stay in place, so
    every hook (ours and the library's hidden-state recorder) keeps working."""

    def __init__(self, layers_mod, ref_layers):
        self.pairs = [(p, q) for i, m in ref_layers.items()
                      for p, q in zip(layers_mod[i].parameters(), m.parameters())]

    def __enter__(self):
        for p, q in self.pairs:
            p.data, q.data = q.data, p.data
        return self

    def __exit__(self, *e):
        for p, q in self.pairs:
            p.data, q.data = q.data, p.data
        return False


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *e):
        return False


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--model-path", default=None, help="override the path in configs/models.json")
    ap.add_argument("--stage", choices=["bn", "rom"], required=True)
    ap.add_argument("--layers", default="0-1")
    ap.add_argument("--tune", choices=["full", "lora"], default="full",
                    help="full: train every weight of the chosen layers (default); lora: low-rank adapters")
    ap.add_argument("--align", choices=["sent", "word", "none"], default="sent")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0,
                    help="Step 2 only: weight of a Bangla captioning loss on (I, b) that keeps Bangla from eroding")
    ap.add_argument("--bn-run", default=None, help="Step 1 output folder (needed for --stage rom)")
    ap.add_argument("--n", type=int, default=1000, help="training captions (0 = all 100K)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-5 for full, 2e-4 for lora")
    ap.add_argument("--lr-proj", type=float, default=2e-5)
    ap.add_argument("--optim", choices=["auto", "adamw8bit", "adamw"], default="auto",
                    help="auto: 8-bit Adam (bitsandbytes) for --tune full on GPU, else torch AdamW. "
                         "Use adamw on large GPUs (40 GB+) or where bitsandbytes is not installed")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=448, help="longest image side in pixels")
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--data-root", default=None,
                    help="folder holding data/captions/final and the images its paths point to (default: the "
                         "project folder). E.g. data/captions/portable: the packed 448-px copy, much faster to read")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--save-every", type=int, default=500,
                    help="optimizer steps between checkpoints; re-running the same command resumes (0 = off)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true", help="smoke test on CPU with a tiny model")
    a = ap.parse_args()
    if a.stage == "rom" and not a.bn_run:
        ap.error("--stage rom needs --bn-run")
    if a.align == "none":
        a.alpha = 0.0
    if a.lr is None:
        a.lr = 1e-5 if a.tune == "full" else 2e-4
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    layers = parse_layers(a.layers)

    proc, model, dev = load_model(a)
    dtype = next(model.parameters()).dtype
    n_layers = len(decoder_layers(model))
    assert max(layers) < n_layers, f"model has {n_layers} decoder layers"
    layers_mod = decoder_layers(model)

    if a.stage == "rom":  # start from the Step-1 Bangla model
        bn = Path(a.bn_run) if Path(a.bn_run).is_absolute() else ROOT / a.bn_run
        bn_args = json.loads((bn / "args.json").read_text(encoding="utf-8"))
        if bn_args.get("tune", "lora") == "full":
            sd = torch.load(bn / "trained.pt", map_location="cpu")
            unknown = set(sd) - set(dict(model.named_parameters()))
            assert not unknown, f"Step-1 weights do not match the model: {list(unknown)[:3]}"
            model.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=False)
        else:
            from peft import PeftModel
            sd = torch.load(bn / "projection.pt", map_location="cpu")
            model.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=False)
            model = PeftModel.from_pretrained(model, str(bn / "adapter")).merge_and_unload()
            layers_mod = decoder_layers(model)
        for p in model.parameters():
            p.requires_grad_(False)

    proj = projection_params(model) if a.stage == "bn" else {}
    ref_layers = {}
    if a.tune == "lora":
        from peft import get_peft_model
        pm = get_peft_model(model, lora_config(a, layers))
        train_params = [p for n, p in pm.named_parameters() if "lora_" in n]
        # the frozen Bangla reference = the same weights with the new adapter off (Step 2 only)
        ref_ctx = pm.disable_adapter if a.stage == "rom" else _null
    else:
        # full fine-tuning of the chosen decoder layers: fp32 master weights for those layers
        # (matmuls still run in bf16 under autocast); their output is cast back to the model dtype
        pm = model
        if a.stage == "rom":  # frozen copies of the Bangla model's chosen layers, for the reference
            ref_layers = {i: copy.deepcopy(layers_mod[i]).to(dtype).requires_grad_(False) for i in layers}
        train_params = []
        for i in layers:
            layers_mod[i].float()
            layers_mod[i].register_forward_hook(lambda m, inp, out: _cast_out(out, dtype))
            train_params += list(layers_mod[i].parameters())
        ref_ctx = (lambda: SwapLayers(layers_mod, ref_layers)) if a.stage == "rom" else _null
    for p in train_params + list(proj.values()):
        p.requires_grad_(True)
    n_tr = sum(p.numel() for p in train_params) + sum(p.numel() for p in proj.values())
    print(f"model {a.model}: {n_layers} decoder layers; {a.tune} training of layers {layers}"
          f"{' + projection' if proj else ''}; {n_tr / 1e6:.1f}M trainable parameters", flush=True)
    if dev != "cpu":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (dev != "cpu" and a.tune == "full") else _null

    droot = ROOT if not a.data_root else (Path(a.data_root) if Path(a.data_root).is_absolute() else ROOT / a.data_root)
    data_dir = droot / "data" / "captions" / "final"
    a.droot = droot
    train = [json.loads(l) for l in open(data_dir / "train_rom.jsonl", encoding="utf-8")]
    val = [json.loads(l) for l in open(data_dir / "val_rom.jsonl", encoding="utf-8")]
    rng = random.Random(a.seed)
    rng.shuffle(train)
    if a.n:
        train = train[: a.n]
    if a.align == "word":
        print(f"word alignment: {sum(len(r['align']) for r in train):,} aligned pairs", flush=True)
    vrng = random.Random(1)
    val_s = vrng.sample(val, min(a.eval_n, len(val)))

    ckpt_path = out / "ckpt.pt"
    resume = ckpt_path.exists() and not (out / "summary.json").exists()
    if resume and (out / "eval_before.json").exists():
        ev0 = json.loads((out / "eval_before.json").read_text(encoding="utf-8"))
    else:
        print("evaluating before training...", flush=True)
        t0 = time.time()
        ev0 = evaluate(a, pm, proc, dev, dtype, val_s, ref_ctx, n_layers, autocast)
        (out / "eval_before.json").write_text(json.dumps(ev0), encoding="utf-8")
        print(f"  NLL {ev0['nll']}  ({time.time() - t0:.0f}s)", flush=True)

    # fixed sample order for the whole run (epochs concatenated), so a resumed run continues
    # exactly where it stopped
    per_epoch = math.ceil(len(train) / a.bs)
    steps = max(1, math.ceil(per_epoch * a.epochs / a.accum))
    order = []
    for ep in range(math.ceil(a.epochs) + 1):
        order += torch.randperm(len(train), generator=torch.Generator().manual_seed(a.seed + ep)).tolist()
    order = order[: steps * a.accum * a.bs]
    groups = [{"params": train_params, "lr": a.lr}]
    if proj:
        groups.append({"params": list(proj.values()), "lr": a.lr_proj})
    opt = None
    if dev != "cpu" and (a.optim == "adamw8bit" or (a.optim == "auto" and a.tune == "full")):
        try:  # 8-bit Adam states: full layers of an 8B model would not fit with fp32 states
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(groups, weight_decay=0.0)
        except Exception as e:  # noqa: BLE001
            print(f"bitsandbytes AdamW8bit unavailable ({e}); using torch AdamW", flush=True)
    if opt is None:
        opt = torch.optim.AdamW(groups, weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    cap_s = Capture(layers_mod, layers) if a.stage == "rom" and a.alpha > 0 else None
    name_of = {id(p): n for n, p in pm.named_parameters()}
    tr_named = {name_of[id(p)]: p for g in groups for p in g["params"]}
    step, micro, seen = 0, 0, 0
    if resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, v in ck["params"].items():
                tr_named[n].copy_(v.to(tr_named[n].dtype))
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, seen = ck["step"], ck["seen"]
        micro = step * a.accum
        torch.set_rng_state(ck["rng"])
        print(f"resumed from step {step}/{steps}", flush=True)
    dl = torch.utils.data.DataLoader(Captions(train, a.max_side, droot), batch_size=a.bs,
                                     sampler=order[micro * a.bs:], num_workers=a.workers,
                                     collate_fn=Collate(proc, a.stage), persistent_workers=a.workers > 0)

    def save_ckpt():
        tmp = out / "ckpt.tmp"
        torch.save({"step": step, "seen": seen, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": torch.get_rng_state(),
                    "params": {n: p.detach().cpu() for n, p in tr_named.items()}}, tmp)
        tmp.replace(ckpt_path)

    log = open(out / "train_log.jsonl", "a" if resume else "w", encoding="utf-8")
    pm.train()
    t_start, step0, seen0 = time.time(), step, seen
    acc = {"cap": 0.0, "align": 0.0, "bn": 0.0, "n": 0}
    if dev != "cpu":
        torch.cuda.reset_peak_memory_stats()
    t_step = time.time()
    done = step >= steps
    while not done:
        for batch in dl:
            x = to_dev(batch["main"], dev, dtype)
            la = torch.zeros((), device=dev)
            if cap_s is not None:
                with torch.no_grad(), ref_ctx(), autocast():
                    cap_s.stop_after = max(layers)
                    try:
                        pm(**{k: v for k, v in to_dev(batch["ref"], dev, dtype).items() if k != "labels"})
                    except Capture.Stop:
                        pass
                    ref_states = {l: h.detach() for l, h in cap_s.out.items()}
                cap_s.stop_after, cap_s.out = None, {}
            with autocast():
                outp = pm(**x)
            lc = outp.loss
            if cap_s is not None:
                la = align_loss(cap_s.out, ref_states, batch["main"], batch["ref"], batch["align"], a.align)
                cap_s.out = {}
            loss = (lc + a.alpha * la) / a.accum
            loss.backward()
            lb = torch.zeros((), device=dev)
            if a.stage == "rom" and a.beta > 0:  # Bangla preservation: separate pass, separate backward
                with autocast():
                    lb = pm(**to_dev(batch["ref"], dev, dtype)).loss
                (a.beta * lb / a.accum).backward()
                if cap_s is not None:
                    cap_s.out = {}
            acc["cap"] += lc.item()
            acc["align"] += la.item()
            acc["bn"] += lb.item()
            acc["n"] += 1
            seen += len(batch["main"]["cap"])
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            dt = time.time() - t_step
            t_step = time.time()
            rec = {"step": step, "loss_cap": round(acc["cap"] / acc["n"], 4),
                   "loss_align": round(acc["align"] / acc["n"], 5), "loss_bn": round(acc["bn"] / acc["n"], 4), "lr": sched.get_last_lr()[0],
                   "sec_per_step": round(dt, 2), "samples": seen,
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev != "cpu" else 0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step == 1 or step % 10 == 0 or step == steps:
                eta = (time.time() - t_start) / max(1, step - step0) * (steps - step)
                print(f"step {step}/{steps}  cap {rec['loss_cap']:.3f}  align {rec['loss_align']:.4f}  bn {rec['loss_bn']:.3f}  "
                      f"{dt:.1f}s/step  peak {rec['peak_gb']} GB  ETA {eta / 60:.0f} min", flush=True)
            acc = {"cap": 0.0, "align": 0.0, "bn": 0.0, "n": 0}
            if a.save_every and step % a.save_every == 0 and step < steps:
                save_ckpt()
            if step >= steps:
                done = True
                break
        done = True  # the sampler holds exactly the remaining batches
    train_min = (time.time() - t_start) / 60
    if cap_s is not None:
        cap_s.remove()

    if a.tune == "lora":
        pm.save_pretrained(str(out / "adapter"))
        if a.stage == "bn":
            torch.save({n: p.detach().cpu() for n, p in proj.items()}, out / "projection.pt")
        else:  # carry the Step-1 projection along so a rom run folder is self-contained
            import shutil
            if (bn / "projection.pt").exists():  # a full-tuned Step 1 keeps it inside trained.pt
                shutil.copy(bn / "projection.pt", out / "projection_from_bn.pt")
    else:  # every changed weight vs the base model, in the model dtype (Step 2 includes Step 1's)
        keep = {id(p) for p in train_params} | {id(p) for p in proj.values()}
        sd = dict(torch.load(bn / "trained.pt", map_location="cpu")) if a.stage == "rom" and \
            (bn / "trained.pt").exists() else {}
        sd.update({n: p.detach().to(dtype).cpu() for n, p in model.named_parameters() if id(p) in keep})
        torch.save(sd, out / "trained.pt")

    print("evaluating after training...", flush=True)
    ev1 = evaluate(a, pm, proc, dev, dtype, val_s, ref_ctx, n_layers, autocast)
    (out / "eval_after.json").write_text(json.dumps(ev1), encoding="utf-8")
    summ = {"stage": a.stage, "tune": a.tune, "layers": layers, "align": a.align, "alpha": a.alpha, "beta": a.beta, "train_samples": seen,
            "steps": steps, "train_minutes": round(train_min, 1),
            "sec_per_step": round(train_min * 60 / max(1, step - step0), 2),
            "samples_per_sec": round((seen - seen0) / max(1e-9, train_min * 60), 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev != "cpu" else 0,
            "nll_before": ev0["nll"], "nll_after": ev1["nll"],
            "cos_at_trained_layers_before": {f: [v[l + 1] for l in layers] for f, v in ev0["cos"].items()},
            "cos_at_trained_layers_after": {f: [v[l + 1] for l in layers] for f, v in ev1["cos"].items()},
            "est_hours_full_100k_1_epoch": round(100_000 / max(1e-9, (seen - seen0) / (train_min * 60)) / 3600, 1),
            "resumed_from_step": step0}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    if ckpt_path.exists():
        ckpt_path.unlink()  # the finished weights are saved above
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
