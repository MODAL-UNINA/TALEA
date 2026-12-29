#!/usr/bin/env python3
"""Scores of the second VLM (LLaVA-1.6 Vicuna 7B) on the 3161 images of the folds.

    HF_HUB_OFFLINE=1 python training/second_opinion/vlm2_llava/scores_vlm2.py

Calls vlm_judge.py without modifying it, with the VLM configuration of the folds (prompt v2, descriptions, side
1024, bf16, no rationale), on the images listed by the placeholder run of the folds (fold_fusion/run_vlm).
Only difference: the tokenizer of this model is loaded with add_prefix_space=None, because with the value of its
tokenizer_config.json transformers tries to rebuild it from the slow version, which requires sentencepiece (not
installed). The model's tokenizer.json is used as it is; the letters A-J remain one token each.
Extra arguments are passed to vlm_judge.py (for example --limit 2 --out <temporary folder> to test the code).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
RUN = os.path.join(SO, "fold_fusion", "run_vlm")

import transformers  # noqa: E402

_load_processor = transformers.AutoProcessor.from_pretrained


def load_processor(model_id, *args, **kwargs):
    if model_id == MODEL:
        kwargs.setdefault("add_prefix_space", None)
    return _load_processor(model_id, *args, **kwargs)


transformers.AutoProcessor.from_pretrained = load_processor

import vlm_judge  # noqa: E402

if __name__ == "__main__":
    vlm_judge.main([RUN, "--model", MODEL, "--splits", "test", "--rationale-below", "0",
                    "--out", os.path.join(HERE, "scores")] + sys.argv[1:])
