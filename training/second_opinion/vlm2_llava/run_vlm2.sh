#!/bin/bash
# Scores of the second VLM (LLaVA-1.6 Vicuna 7B) on the 3161 images of the folds, then the fusion. GPU 2. No network
# access to Hugging Face (HF_HUB_OFFLINE=1): the model is already in the local cache, no download.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
D=training/second_opinion/vlm2_llava
export HF_HUB_OFFLINE=1
echo "$(date "+%F %T") start LLaVA-1.6 scores (GPU 2)" >> $D/status.log
CUDA_VISIBLE_DEVICES=2 python $D/scores_vlm2.py >> $D/scores.log 2>&1; rc=$?
echo "$(date "+%F %T") end scores exit $rc" >> $D/status.log
[ $rc -eq 0 ] || exit $rc
python $D/fusion_vlm2.py >> $D/fusion.log 2>&1; rc=$?
echo "$(date "+%F %T") end fusion exit $rc" >> $D/status.log
