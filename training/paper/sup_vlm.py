#!/usr/bin/env python3
"""Question and class descriptions given to the VLM, for the supplementary material.

It does not rewrite the texts by hand: it uses build_prompt, candidates and the descriptions of
training/second_opinion, and checks that they are those of the fold run
(run_vlm/second_opinion/Qwen2.5-VL-7B-Instruct_prompt-v2/vlm_config.json): same version and same sha256 of the
descriptions, same example prompt. Writes sup_vlm.tex into this folder.

Usage, from the repository root:  python training/paper/sup_vlm.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(os.path.dirname(HERE), "second_opinion")
sys.path.insert(0, SO)
from common import CLASSES, DESCRIPTIONS, FIXED, candidates  # noqa: E402
from vlm_judge import DEFAULT_MODEL, LETTERS, PROMPT_VERSION, build_prompt, load_descriptions  # noqa: E402

CFG = os.path.join(SO, "fold_fusion", "run_vlm", "second_opinion",
                   "Qwen2.5-VL-7B-Instruct_prompt-v2", "vlm_config.json")
NAMES = {"healthy": "Healthy (H)", "brown_rot": "Brown rot (BR)", "leaf_curl": "Peach leaf curl (LC)", "scab":
        "Scab (Sc)", "sharka": "Sharka (Sh)", "psa": "PSA", "brown_spot": "Brown spot of pear (BS)"}
HOSTS = ["peach", "apricot", "cherry", "plum", "almond", "apple", "pear", "kiwi", "unknown"]
HOSTS_EN = {"kiwi": "kiwifruit", "unknown": "unknown"}


def tex(s):
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("#", r"\#").replace("$", r"\$"))


def main():
    cfg = json.load(open(CFG))
    desc = load_descriptions(DESCRIPTIONS)
    assert cfg["model"] == DEFAULT_MODEL and cfg["prompt_version"] == PROMPT_VERSION
    assert (cfg["descriptions_version"], cfg["descriptions_sha256"]) == (desc["version"], desc["_sha256"])
    assert not cfg["organ_in_prompt"] and not cfg["without_host"]
    example = build_prompt(desc, "peach", candidates("peach", CLASSES) + FIXED)
    assert example == cfg["example_prompt"], "the prompt is no longer the one of the fold run"

    out = [r"\subsection*{Question and class descriptions given to the vision-language model}",
           r"\label{sec:s-vlm}",
           f"The vision-language model ({tex(cfg['model'])}, {cfg['dtype']}, images resized to at most "
           f"{cfg['max_side']} pixels on the longer side) receives the photograph and one multiple-choice question. "
           r"The options are the classes possible for the host (Table~\ref{tab:s-hosts}) and two fixed options. "
           r"The question is asked once for every cyclic rotation of the options, so that every option appears "
           r"once in every position; for each rotation we read the probabilities that the model assigns to the "
           r"option letters as the first answer token, renormalise them over the letters, and average them over "
           r"the rotations. No text is generated and the organ is not given. The descriptions were written by the "
           r"authors from general knowledge of plant pathology and have not been "
           r"reviewed by a plant pathologist. The question for a peach photograph, in the first rotation, is:",
           r"\begin{quote}\small"]
    rows = example.split("\n")
    out += [tex(r) + (r" \\" if i < len(rows) - 1 else "") for i, r in enumerate(rows)]
    out += [r"\end{quote}", "",
            r"The host is named as follows; for photographs whose host could not be recognised all seven classes "
            r"are offered.", r"\begin{itemize}\small"]
    out += [rf"\item {HOSTS_EN.get(h, h)}: ``{tex(desc['hosts'][h])}''" for h in HOSTS]
    out += [r"\end{itemize}", "", r"Class descriptions (the host-specific variant replaces the general one for the "
            r"hosts listed):", r"\begin{itemize}\small"]
    for c in CLASSES:
        d = desc["classes"][c]
        out.append(rf"\item \textbf{{{NAMES[c]}}}: ``{tex(d['description'])}''")
        for h, t in (d.get("per_host") or {}).items():
            out.append(rf"\\ \emph{{{HOSTS_EN.get(h, h)}}}: ``{tex(t)}''")
    out += [r"\end{itemize}", "", r"Fixed options:", r"\begin{itemize}\small"]
    out += [rf"\item ``{tex(desc['options_fixed'][f])}''" for f in FIXED]
    out += [r"\end{itemize}", "",
            r"\begin{table}[h]", r"\centering", r"\small",
            r"\caption{Classes possible for each host (host constraint), used by the classifiers and as the options "
            r"of the question to the vision-language model.}", r"\label{tab:s-hosts}",
            r"\begin{tabular}{ll}", r"\toprule", r"Host & Possible classes \\", r"\midrule"]
    for h in HOSTS:
        out.append(f"{HOSTS_EN.get(h, h).capitalize()} & "
                   f"{', '.join(NAMES[c].split(' (')[0] if '(' in NAMES[c] else NAMES[c] for c in candidates(h, CLASSES))} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    n_opt = {h: len(candidates(h, CLASSES)) + len(FIXED) for h in HOSTS}
    assert max(n_opt.values()) <= len(LETTERS)
    open(os.path.join(HERE, "sup_vlm.tex"), "w").write("\n".join(out))
    print("written sup_vlm.tex; options per host:", n_opt)


if __name__ == "__main__":
    main()
