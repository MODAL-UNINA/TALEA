# TALEA: tail-aware federated learning for rare fruit tree diseases across heterogeneous orchard clients

Code, image lists, client partitions, folds and label provenance of the accompanying
paper (under review), in a single repository: data preparation, training, second opinion of a vision-language
model, source-grounded advisor, test on edge devices and replication on the AGRIFOLD datasets.

The repository contains **no images, no model weights and no results**. Every image is listed in a manifest with
its source, licence and SHA-256, so that the dataset can be rebuilt from the original sources. Metrics, predictions,
model outputs and summaries are not included: the scripts write them when the analyses are run (see *Running*). The
only exception is `figures/`, with the two figures of heatmaps of the paper.

Code, data and documentation are in English. Class labels: `healthy`, `brown_rot`, `leaf_curl` (peach leaf curl),
`scab` (apple and pear scab), `sharka`, `psa` (bacterial canker of kiwifruit), `brown_spot` (brown spot of pear). The
client `further_sources` groups the minor sources. The advisor answers Italian growers from Italian regional sheets:
its prompts, scenarios, records and the regime values `integrato` (integrated) and `biologico` (organic) are in
Italian, and so are the texts of the sources under `advisor/sources/`.

## Layout

| Path | Content |
|---|---|
| `*_manifest.csv`, `plantseg_Metadata_clean.csv` | one row per image: source URL, licence, attribution, SHA-256, size, reviewed label (`reviewed_disease`), host, organ, split (`split_saw`), client, duplicate group |
| `excluded.csv`, `summary.json` | images removed during cleaning (exact duplicates, conflicting labels) and counts |
| `scripts/` | data collection, deduplication, metadata standardisation, split construction (`make_splits.py`), checks |
| `training/` | data loading, models, centralised and federated training, evaluation, heatmaps (see `training/README.md`) |
| `training/<analysis>/` | one folder per analysis: `queue.txt` (exact command lines), `run.sh` (launcher) and the script that summarises its runs |
| `training/cv_runs/`, `training/cv_seed*/` | runs of the cross-validation and of the further seeds |
| `training/cv/` | grouped five-fold cross-validation: `fold0.csv` … `fold4.csv` are the splits used in the paper, `assignment.csv` the group and decile of every image |
| `training/robustness/` | alternative client partitions (`client_*.csv`), random per-image folds (`random_fold*.csv`) and leave-one-source-out splits (`loso_*.csv`) |
| `training/label_provenance/` | label provenance: origin of the label of every image (`per_image.csv`, categories in `README.md`) |
| `training/second_opinion/` | second opinion of a vision-language model on uncertain images (see its README) |
| `training/jetson/` | real federation and inference cost on ten Jetson devices |
| `training/agrifold/`, `training/agrifold_data/` | replication on the public datasets of AGRIFOLD |
| `training/paper/` | scripts that build the tables and figures of the paper from the summaries written by the analyses |
| `figures/` | the two figures of heatmaps of the paper, with the credits of the photographs (`CREDITS.csv`) |
| `advisor/` | source-grounded advisor: knowledge base, generation and evaluation (see its README); the lexicon of active substances and the evaluation scenarios are written by `build_lexicon.py` and `scenarios.py` |

## Environment

```bash
conda env create -f training/environment.yml
conda activate sowres-train
```

Install any extra package with the constraints file, so that pip does not replace torch:

```bash
pip install -c training/pip_constraints.txt <package>
```

The scripts in `advisor/` that read PDF files (`extract_integrated.py`, `build_lexicon.py`, `list_pests.py`)
also need `pdfplumber`. Pre-trained weights are loaded from the standard caches: DINOv2 from `torch.hub`,
the vision-language and language models (Qwen2.5-VL-7B-Instruct, LLaVA-1.6, Qwen2.5-7B-Instruct) from Hugging Face.

## Data

1. Download the images from the sources listed in the manifests (`source_url`, `dataset`, `license`, `attribution`).
2. Place each image at `<repository>/<local_path>` (for example `peach/Diseased_leaf/Diseased_leaf_00.jpg`).
3. Check the files against the `sha256` column: the splits refer to images by hash.

The image folders are listed in `.gitignore`. Licences differ between sources and are recorded per image; the
images must not be redistributed outside the terms of their licence.

For the replication on the AGRIFOLD datasets, the data live outside the repository, in `agrifold_data/` by default
or in the folder given by the environment variable `AGRIFOLD_DATA` (download and extraction:
`training/agrifold_data/`).

## Running

All commands are run from the root of the repository. Example, one fold of the main comparison (DINOv2, SCAFFOLD):

```bash
python training/train_federated.py --arch dinov2_vits14 --amp --workers 6 \
    --merge plantseg=plantseg,plantseg_v2 --merge further_sources=wikimedia_commons,theses_oa,figure_cc_by \
    --host-mask --rounds 200 --patience 30 --lr 5e-5 --strategy scaffold --seed 42 \
    --split-file training/cv/fold0.csv --name cv_f0_scaffold_lr5e-5_seed42
```

Each run writes a new numbered folder in `training/runs/` with its configuration, log, history, checkpoints and
evaluation. The exact command lines of every analysis are in the `queue.txt` file of its folder; `run.sh` runs
them. Once the runs of an analysis are complete, its summary script (`summary*.py`) writes the summary (`SUMMARY.md`) and the CSV tables in the folder of the analysis; the scripts in
`training/paper/` read those tables. The code names these output files: none of them is
distributed here. The run numbers quoted in command lines and scripts are those of the original runs;
new runs receive new numbers. The exploratory runs made on the fixed split (model screening, learning-rate search, aggregation
variants) are reported in the paper, but their launch files are not part of this repository. The launchers were written for a server with four GPUs and pick a free GPU among those listed in the script:
change the GPU indices (or `CUDA_VISIBLE_DEVICES`) for another machine.

Other environment variables used by some scripts: `AGRIFOLD_DATA` (AGRIFOLD data), `ARCHIVES_BIN` (folder with `bsdtar` and `7z`), `SOWRES_IMAGE` (docker
image with PyTorch for the Jetson devices, used by `training/jetson/start_*.sh`).

## Figures

`figures/heatmap_main.png` and `figures/heatmap_supplementary.png` (also as PDF) are the figures of explanation
maps of the paper and of its supplementary material: gradient-weighted attention of DINOv2 ViT-S/14 and Grad-CAM of
ConvNeXt-Tiny and VGG16-ECA on test images of the development split. The number in each map is the probability of the
true class; on a red background, the model misclassifies the image. The photographs are openly licensed (CC0, CC BY,
public domain), cropped, resized and overlaid with the maps; author, licence and address of each one are in
`figures/CREDITS.csv`. They are built by `training/paper/figure_heatmap_sup.py`.

![Heatmaps](figures/heatmap_main.png)

## Licence

Code: Apache License 2.0 (`LICENSE`). Images and third-party data: the licence of each source, as recorded in the
manifests. The photographs in `figures/` keep the licence of their source (`figures/CREDITS.csv`).

The records in `advisor/base/` are transcribed from the 2026 integrated pest management sheets of Regione
Emilia-Romagna (addresses and checksums of the original PDF files in `advisor/sources/dpi_er_2026/manifest.csv`). The legal notes of the regional website
(<https://www.regione.emilia-romagna.it/note-legali>) release its content, unless stated otherwise, under CC BY 4.0.
`advisor/sources/reg_eu_2021_1165/annex_I.csv` is taken from Annex I of Commission Implementing Regulation (EU)
2021/1165, consolidated text (source: EUR-Lex, © European Union). Only the texts published by the
Region and in the Official Journal of the European Union are authoritative.
