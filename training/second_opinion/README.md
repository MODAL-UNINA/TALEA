# Second opinion of a VLM

An open vision-language model (VLM), run locally, reviews the images on which the classifier is uncertain. The CNN
and the federated training do not change: the work uses the saved predictions of a run (`eval_val/predictions.csv`,
`eval_test/predictions.csv`). Results go to `<run>/second_opinion/<tag>/`; the rest of the run folder is not
touched.

| File | Content |
|---|---|
| `class_descriptions.yaml` | symptoms per class (and per host) given to the VLM; not reviewed by a plant pathologist |
| `conformal.py` | LAC conformal prediction sets calibrated on the field validation set: which images go to the VLM |
| `vlm_judge.py` | VLM scores on all val and test images (GPU), with a per-image cache |
| `fuse_eval.py` | CNN + VLM combination (policies P1, P2, P3), comparison with the CNN alone, plots (no GPU) |
| `fusion_all.py` | variant: CNN + VLM fusion on all images, a chosen on the field validation set; writes to `<tag>_fusion-all_images/` |
| `common.py` | reading the run, possible classes per host |

## How it works

1. **Which images go to the VLM.** LAC conformal prediction sets: on the field validation set a threshold is fixed
   such that the set {classes with p ≥ threshold} contains the true class in 95% of cases (alpha = 0.05). Every
   image whose set does not have exactly one class goes to the VLM. With this CNN, APS sends almost all images to
   the VLM.
2. **The question to the VLM.** Multiple choice among the possible classes for the host, with the symptom
   descriptions, plus "none of the above" and "photo cannot be assessed". The probabilities of the answer letter are
   read and averaged over all rotations of the option order. The VLM sees all images: alpha and the policies can then
   be changed without running it again.
   The two fixed options also rotate with the classes, and every rotation is saved (prompt `v2`).
3. **The policies** (on the routed images; the others stay with the CNN): P1 accepts the CNN class only if the VLM
   agrees, otherwise abstains; P2 fusion p_CNN^a · p_VLM^(1−a) over the classes of the set (a = 0.5 by default); P3
   the VLM decides. Comparisons: S0 CNN alone, S1 CNN abstaining on the same images (the baseline to beat), S2 VLM
   alone.

```bash
python3 training/second_opinion/conformal.py training/runs/<run> --alpha 0.03 0.05 0.10   # how many images go to the VLM
```

## Usage

The VLM uses the same environment as the training, `sowres-train`, with transformers and accelerate (already in
`training/environment.yml`). In an environment that already exists, always add them with the constraints file,
otherwise pip replaces the conda torch:

```bash
conda activate sowres-train && pip install -c training/pip_constraints.txt "transformers==4.57.6" "accelerate>=1.2,<2"
```

A GPU with at least ~18 GB free is needed (with `--load-4bit` and `bitsandbytes`, ~8 GB are enough). The first run
downloads Qwen2.5-VL-7B-Instruct (Apache 2.0, ~16 GB) into the Hugging Face cache.

```bash
python3 training/second_opinion/vlm_judge.py training/runs/<run> --splits test --limit 2   # test on 2 images
python3 training/second_opinion/vlm_judge.py training/runs/<run>                           # scores on val and test
python3 training/second_opinion/fuse_eval.py training/runs/<run>                           # policies P1-P3, no GPU
python3 training/second_opinion/fusion_all.py training/runs/<run>                       # fusion on all images, no GPU
```

If a run is interrupted, the same command resumes from the missing images (`vlm_cache.jsonl`). The analyses on the
folds use the fusion on all images (`fusion_all.py`), which writes to `<tag>_fusion-all_images/`; their scripts are in
the subfolders `fold_fusion/`, `cnn_control/`, `vlm2_llava/`, `memorisation/` and `vlm_unknown/`.

## What is in `<run>/second_opinion/<tag>/`

| File | Content |
|---|---|
| `vlm_scores.csv`, `vlm_cache.jsonl`, `vlm_config.json` | VLM scores per image, model, and versions of the prompt and descriptions |
| `decisions.csv` | per image: conformal prediction set, VLM choice, decisions S2, P1, P2, P3, VLM textual rationale |
| `metrics.json`, `README.md` | metrics with 95% intervals, AURC, outcomes on the routed images, sensitivity to alpha |
| `risk_coverage.png` | error on the accepted images as coverage varies: CNN against CNN + VLM (P2) and VLM alone |
| `comparison_metrics.png` | accuracy and macro-F1 on the accepted images with 95% CI, and coverage, for all systems |
| `outcomes_routed.png` | on the routed images: corrected by the VLM, spoiled, abstentions |
| `confusion_cnn_vs_p2.png` | confusion matrices of the CNN and of P2 |
| `sensibilita_alpha.png` | accuracy and routed images as alpha varies |
| `grid_routed.png` | the routed images with true class, CNN, VLM and final decision |

Code test without GPU or model (synthetic probabilities, never in the run folder):

```bash
python3 training/second_opinion/vlm_judge.py training/runs/<run> --backend dummy --out /tmp/dry_run_vlm
python3 training/second_opinion/fuse_eval.py training/runs/<run> --out /tmp/dry_run_vlm
```
