#!/usr/bin/env python3
"""VLM second opinion: VLM scores on every val and test image of a run.

For every image the VLM receives the photo, the host and a multiple-choice question: the options are ALL the classes
possible for the host (table of --host-mask), with the symptom description from class_descriptions.yaml, plus
two fixed options ("none of the above", "photo cannot be assessed"). The probability of the first letter of the
answer is read (log-probabilities over the letters A, B, C...), without generating text. The question is repeated
rotating the order of ALL the options, including the two fixed ones (n options = n questions: every option goes
through every position), and averaged, because VLMs prefer certain positions. Every rotation stays in the cache
(field "rotations"), to measure the position preference.

Prompt v2: the two fixed options also rotate.

--without-host (test without the host constraint): every image is treated as of unknown host, so the prompt does
not name the plant ("a fruit tree of unknown species") and the options are all the classes, plus the two fixed ones.
It goes with a CNN trained without --host-mask. Tag with suffix _without-host.

The VLM does not depend on the run (it sees only photo and host): fuse_eval.py then restricts its probabilities to
the classes of the CNN conformal prediction set. So alpha, thresholds and policies can be changed without running
the VLM again.

The run folder is not touched: everything goes to <run>/second_opinion/<tag>/ (tag = model name, plus
_prompt-<version> from v2 on):
- vlm_cache.jsonl: one line per image, written as soon as it is computed (an interrupted run resumes where it was);
- vlm_scores.csv: the probabilities per image (columns p_vlm_<class>, p_vlm_none, p_vlm_not_assessable);
- vlm_config.json: model, version of the prompt and of the descriptions, libraries, GPU.

Usage (from the repository root, on a GPU with at least ~18 GB free for a 7B model in bf16; with --load-4bit
~8 GB are enough):
    CUDA_VISIBLE_DEVICES=3 nohup python3 training/second_opinion/vlm_judge.py training/runs/<run> >> training/second_opinion/launches.log 2>&1 &
Quick code test without a model (synthetic probabilities, separate folder):
    python3 training/second_opinion/vlm_judge.py training/runs/<run> --backend dummy --limit 20 --out /tmp/dry_run_vlm
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASSES, DESCRIPTIONS, FIXED, candidates, load_predictions, model_tag, out_dir, run_info  # noqa: E402

PROMPT_VERSION = "v2"  # change it if the prompt changes (text or option order): it enters the cache key
LETTERS = "ABCDEFGHIJ"
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"  # Apache 2.0


def load_descriptions(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    with open(path, "rb") as f:
        d["_sha256"] = hashlib.sha256(f.read()).hexdigest()[:12]
    return d


def option_text(desc, option, host):
    if option in FIXED:
        return desc["options_fixed"][option]
    c = desc["classes"][option]
    return (c.get("per_host") or {}).get(host, c["description"])


def build_prompt(desc, host, options, organ=None, explain=False):
    host_txt = desc["hosts"].get(host, desc["hosts"]["unknown"])
    lines = [f"You are an expert plant pathologist. The photo shows {host_txt}."]
    if organ:
        lines.append(f"Plant part shown: {organ.replace(';', ', ')}.")
    lines.append("Which option best describes what is visible in the photo?")
    lines += [f"{L}. {option_text(desc, o, host)}" for L, o in zip(LETTERS, options)]
    if explain:
        lines.append("First describe in one or two short sentences the visible signs that decide the answer, "
                     "then write 'Answer: ' followed by the letter.")
    else:
        lines.append("Answer with the letter of one option only.")
    return "\n".join(lines)


def load_image(root, rel_path, max_side):
    img = Image.open(os.path.join(root, rel_path))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_side, max_side))
    return img


class HFJudge:
    """Hugging Face VLM with chat template (tested for the Qwen2.5-VL family)."""

    def __init__(self, model_id, dtype="bfloat16", load_4bit=False):
        import torch
        import transformers
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLM
        self.torch = torch
        kw = {"torch_dtype": getattr(torch, dtype), "device_map": "cuda" if torch.cuda.is_available() else "cpu"}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=getattr(torch, dtype))
        self.model = AutoVLM.from_pretrained(model_id, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        tok = self.proc.tokenizer
        self.letter_ids = []
        for L in LETTERS:
            ids = tok.encode(L, add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(f"letter {L} is not a single token for {model_id}: another way to read the answer is needed")
            self.letter_ids.append(ids[0])
        self.info = {"transformers": transformers.__version__, "torch": torch.__version__,
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}

    def _inputs(self, image, prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inputs = self.proc(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        for k, v in inputs.items():
            if self.torch.is_floating_point(v):
                inputs[k] = v.to(self.model.dtype)
        return inputs

    def letter_probs(self, image, prompt, n):
        """Probabilities of the first n letters as first token of the answer, renormalised among themselves, and the
        mass the model puts on those letters (low = the model does not answer in the requested format)."""
        with self.torch.inference_mode():
            logits = self.model(**self._inputs(image, prompt)).logits[0, -1].float()
        lp = self.torch.log_softmax(logits, -1)[self.letter_ids[:n]]
        return self.torch.softmax(lp, -1).cpu().numpy(), float(lp.exp().sum())

    def explain(self, image, prompt, max_new_tokens=120):
        inputs = self._inputs(image, prompt)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


class DummyJudge:
    """Synthetic (deterministic) probabilities to test the code without GPU. Not for results."""

    info = {"backend": "dummy"}

    def letter_probs(self, image, prompt, n):
        rng = np.random.default_rng(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))
        p = rng.dirichlet(np.ones(n) * 0.5)
        return p, 1.0

    def explain(self, image, prompt, max_new_tokens=120):
        return "dummy"


def default_tag(model_id, organ=False, without_host=False):
    """Results subfolder: v1 has no suffix; from v2 on, the prompt version is in the name."""
    suffix = "" if PROMPT_VERSION == "v1" else f"_prompt-{PROMPT_VERSION}"
    return model_tag(model_id) + suffix + ("_organ" if organ else "") + ("_without-host" if without_host else "")


def score_image(judge, desc, img, host, classes, organ=None):
    """Average over the cyclic rotations of all the options (classes possible for the host + the two fixed ones).
    Returns (mean probabilities per option, mean mass on the letters, n questions, details of the rotations)."""
    options = candidates(host, classes) + FIXED
    acc = np.zeros(len(options))
    masses, rotations = [], []
    for s in range(len(options)):
        order = options[s:] + options[:s]
        p, mass = judge.letter_probs(img, build_prompt(desc, host, order, organ), len(order))
        masses.append(mass)
        rotations.append({"order": order, "p": [round(float(x), 6) for x in p], "mass": round(mass, 6)})
        for o, pp in zip(order, p):
            acc[options.index(o)] += pp
    acc /= len(options)
    return dict(zip(options, acc.tolist())), float(np.mean(masses)), len(options), rotations


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tag", default=None, help="subfolder of <run>/second_opinion (default: model name)")
    ap.add_argument("--out", default=None, help="output folder instead of <run>/second_opinion/<tag>")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--backend", choices=["hf", "dummy"], default="hf")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--load-4bit", action="store_true", help="4-bit quantisation (needs bitsandbytes)")
    ap.add_argument("--max-side", type=int, default=1024, help="maximum side of the image given to the VLM, in pixels")
    ap.add_argument("--organ", action="store_true", help="ablation: tells the VLM the plant part from the metadata")
    ap.add_argument("--without-host", action="store_true",
                    help="test without the host constraint: the VLM does not know the plant and chooses among all classes")
    ap.add_argument("--rationale-below", type=float, default=0.95,
                    help="textual rationale for the images with CNN confidence below this threshold (0 = never)")
    ap.add_argument("--descriptions", default=DESCRIPTIONS)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per split (tests)")
    args = ap.parse_args(argv)

    root, _, classes = run_info(args.run)
    desc = load_descriptions(args.descriptions)
    missing = [c for c in classes if c not in desc["classes"]]
    if missing:
        sys.exit(f"descriptions missing for: {missing}")
    tag = args.tag or ("dummy" if args.backend == "dummy" else default_tag(args.model, args.organ, args.without_host))
    out = out_dir(args.run, tag, args.out)
    model_name = "dummy" if args.backend == "dummy" else args.model
    key_base = f"{model_name}|{PROMPT_VERSION}|{desc['version']}|{desc['_sha256']}|organ={args.organ}|{args.max_side}"

    cache_path = os.path.join(out, "vlm_cache.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            for line in f:
                r = json.loads(line)
                cache[r["key"]] = r

    frames = [load_predictions(args.run, s, root) for s in args.splits]
    df = pd.concat([f.head(args.limit) if args.limit else f for f in frames], ignore_index=True)
    if args.without_host:
        df["host"] = "unknown"  # all classes, prompt without the plant name
    todo = [i for i, r in df.iterrows() if f"{key_base}|{r.sha256}|{r.host}" not in cache]
    print(f"{len(df)} images ({', '.join(args.splits)}), {len(df) - len(todo)} already in cache, {len(todo)} to do; "
          f"output: {out}", flush=True)

    judge = None
    if todo:
        judge = DummyJudge() if args.backend == "dummy" else HFJudge(args.model, args.dtype, args.load_4bit)
    probs_cols = ["p_" + c for c in classes]
    t_start = time.time()
    with open(cache_path, "a") as f:
        for n_done, i in enumerate(todo, 1):
            r = df.loc[i]
            t0 = time.time()
            # the dummy VLM does not look at the photo: no disk read (tests stay fast also over the network)
            img = load_image(root, r.local_path, args.max_side) if args.backend == "hf" else None
            organ = r.organ if args.organ and isinstance(r.organ, str) else None
            p, mass, n_prompt, rotations = score_image(judge, desc, img, r.host, classes, organ)
            rationale = ""
            if args.rationale_below > 0 and r[probs_cols].astype(float).max() < args.rationale_below:
                opts = candidates(r.host, classes) + FIXED
                rationale = judge.explain(img, build_prompt(desc, r.host, opts, organ, explain=True))
                rationale = f"[{' '.join(f'{L}={o}' for L, o in zip(LETTERS, opts))}] {rationale}"
            rec = {"key": f"{key_base}|{r.sha256}|{r.host}", "sha256": r.sha256, "host": r.host,
                   "p": p, "mass_letters": mass, "n_prompt": n_prompt, "rotations": rotations, "rationale": rationale,
                   "seconds": round(time.time() - t0, 2)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cache[rec["key"]] = rec
            if n_done % 25 == 0 or n_done == len(todo):
                el = time.time() - t_start
                print(f"  {n_done}/{len(todo)}  {el / n_done:.1f} s/image, ~{el / n_done * (len(todo) - n_done) / 60:.0f} min left",
                      flush=True)

    rows = []
    for _, r in df.iterrows():
        rec = cache[f"{key_base}|{r.sha256}|{r.host}"]
        row = {"sha256": r.sha256, "split": r.split, "host": r.host,
               "candidates": ";".join(candidates(r.host, classes))}
        for o in classes + FIXED:
            row["p_vlm_" + o] = rec["p"].get(o, np.nan)
        opts = {o: v for o, v in rec["p"].items()}
        row["vlm_top"] = max(opts, key=opts.get)
        row.update({k: rec[k] for k in ("mass_letters", "n_prompt", "rationale", "seconds")})
        rows.append(row)
    scores = pd.DataFrame(rows)
    scores.to_csv(os.path.join(out, "vlm_scores.csv"), index=False)
    cfg = {"run": os.path.abspath(args.run), "model": model_name, "backend": args.backend, "dtype": args.dtype,
           "load_4bit": args.load_4bit, "max_side": args.max_side, "organ_in_prompt": args.organ,
           "without_host": args.without_host, "prompt_version": PROMPT_VERSION, "descriptions_version": desc["version"],
           "descriptions_sha256": desc["_sha256"], "splits": args.splits, "n_images": len(scores),
           "example_prompt": build_prompt(desc, ex_host := ("unknown" if args.without_host else "peach"),
                                         candidates(ex_host, classes) + FIXED),
           "python": platform.python_version(), **(judge.info if judge else {})}
    with open(os.path.join(out, "vlm_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    low = (scores.mass_letters < 0.5).sum()
    print(f"written {os.path.join(out, 'vlm_scores.csv')} ({len(scores)} rows)."
          + (f" WARNING: {low} images with mass on the letters < 0,5 (the model does not answer in the format)." if low else ""))
    nxt = "fusion_all.py" + (" --without-host" if args.without_host else "")
    print(f"Next: python3 training/second_opinion/{nxt} {args.run} --tag {tag}")


if __name__ == "__main__":
    main()
