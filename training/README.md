# Training of the extended AGRIFOLD classifier

Code to retrain the AGRIFOLD classifier
(*Expert Systems with Applications* 2025) on the 6
target diseases and on `healthy`, reading the manifests of the repository directly. This folder contains no images.

| File | Content |
|---|---|
| `data.py` | manifest reading (`split_saw`, `reviewed_disease`, `host`, `organ`), Dataset, augmentation, class weights |
| `model.py` | VGG16 + 5 ECA (AGRIFOLD architecture), ConvNeXt-Tiny, DINOv2 ViT-S/14 and other comparison networks, Grad-CAM |
| `train_central.py` | centralised training: the reference for federated learning |
| `train_federated.py` | simulated federated learning with the AGRIFOLD scheme: FedAvg, FedProx, SCAFFOLD, FedDyn, FedACG |
| `evaluate.py` | metrics per disease, host, organ and client, with 95% confidence intervals |
| `plots.py` | PNG plots: training curves, confusion matrix, recall/precision per class, Grad-CAM grid |
| `per_dataset.py` | accuracy and loss per source dataset on val+test, with other seeds as dots (`<run>/per_dataset.png`) |
| `second_opinion/` | second opinion of a VLM on the uncertain images of a run, without retraining (see its README) |
| `environment.yml` | conda environment (same versions as the AGRIFOLD repository) |

## Usage

```bash
conda env create -f training/environment.yml && conda activate sowres-train
python3 training/train_central.py                          # AGRIFOLD baseline: VGG16-ECA, SGD lr 1e-4, 50 epochs
python3 training/train_central.py --arch efficientnet_b0 --optimizer adamw --lr 3e-4
python3 training/evaluate.py training/runs/<run>           # re-evaluates a run (default: test, best.pt) and redoes the plots
python3 training/plots.py training/runs/<run>              # plots only, from the CSVs, without model or GPU
```

Every launch creates a new numbered folder, `training/runs/<NNN>_<arch>[_<name>]/` (e.g. `002_vgg16_eca_baseline`,
with `--name baseline`): a run never overwrites another one, even if two start together. If `--out` is given a
folder already in use, `_2`, `_3`... is appended. Inside are `train.log` (all the output of the run), `config.json`,
`data_used.csv` (SHA-256 and split of every image used), `history.csv`, `best.pt` (best validation loss),
`last.pt`, `eval_val/` and `eval_test/` with `predictions.csv`, `metrics.json`, `per_class.csv`, `per_group.csv`,
`confusion.csv`.

Background launch on a server (GPU 3). The `nohup` file is only needed for the errors that arrive before the run
has its own folder; with `>>` it is appended to and nothing is lost:

```bash
CUDA_VISIBLE_DEVICES=3 nohup python3 training/train_central.py --amp --workers 8 --epochs 100 --name baseline >> training/launches.log 2>&1 &
```

Launch the command only once: two identical launches both start (they take 003 and 004) and share the GPU.

### Subset of classes (`--classes`)

`--classes healthy,brown_rot,leaf_curl,scab,psa` trains only on those classes (ablation: how much sharka and
brown spot, with 2-3 val and test images, cost the other classes). The class index always follows the order of
`CLASSES` in `data.py`. The images of the excluded classes do not enter training; at the end the model classifies
them anyway and `eval_excluded/` shows what it calls them (`predicted.csv`) and with how much confidence compared with
the test set of the known classes (`confidence.csv`): this is the behaviour when faced with a disease it does not
know, to be documented. Such a model does not cover the goal of the project (6 diseases): it serves as a comparison,
not as a model to deliver.

### Host constraint (`--host-mask`)

Each disease appears only on certain plants (`HOSTS_BY_CLASS` in `data.py`: sharka on stone fruits, PSA on kiwifruit,
peach leaf curl on peach and almond, apple scab on apple and pear, brown spot on pear, brown rot on stone and pome
fruits). With `--host-mask` the diseases impossible for the host of the image get logit -1e4 (probability ~0) in
training, validation, test and in `evaluate.py`; an unknown host constrains nothing. In the app the host is given by
the farmer. AGRIFOLD does not have it. The table is agronomic and must be validated by a plant pathologist; if an
image has a disease impossible for its host, training stops with the list of the images.

```bash
CUDA_VISIBLE_DEVICES=3 nohup python3 training/train_central.py --amp --workers 8 --epochs 100 --host-mask --name 7classes_constraint_host >> training/launches.log 2>&1 &
```

## Federated learning (`train_federated.py`)

Same client and aggregation scheme as AGRIFOLD (paper, sec. 4, and `Scripts/FL` of its repository):

- one client per source, as the 12 datasets → 12 clients of AGRIFOLD;
- all clients take part in every round, synchronously;
- 5 local epochs per round with SGD (lr 1e-4, momentum 0.9), with the optimiser re-created at every round;
- FedAvg aggregation weighted by the number of train images, W = Σ nᵢWᵢ / Σ nᵢ;
- 100 rounds;
- `--strategy fedavg | fedprox | scaffold`, with FedProx at μ = 0.9 as in the paper.

The rest: 224 px, host constraint, cross-entropy weighted 1/√n, batch 32,
AMP. The simulation runs in a single process: the clients train one after the other starting from the same global
model, and the result is the same as that of a synchronous round with Flower.

The exact command lines of the runs of the paper (DINOv2 ViT-S/14, ConvNeXt-Tiny and VGG16-ECA on the five folds) are
in `training/cv_runs/queue.txt` and in the `queue*.txt` files of the analysis folders.

The clients need not be 12. With `--merge name=source1,source2` (repeatable) several sources become a single
client; the sources not listed stay one client each. The run's `clients.csv` shows which sources each client has and
how many images per class.

```bash
# 12 clients, one per source (as AGRIFOLD)
CUDA_VISIBLE_DEVICES=3 nohup python3 training/train_federated.py --amp --workers 8 --host-mask --strategy fedavg --name fedavg_12client >> training/launches.log 2>&1 &
# 9 clients: plantseg_v2 merged into plantseg, the three tiny sources together
CUDA_VISIBLE_DEVICES=3 nohup python3 training/train_federated.py --amp --workers 8 --host-mask --strategy fedavg --merge plantseg=plantseg,plantseg_v2 --merge further_sources=wikimedia_commons,theses_oa,figure_cc_by --name fedavg_9client >> training/launches.log 2>&1 &
```

Compared with the AGRIFOLD code:

- Val and test are the common ones from `make_splits.py`, i.e. the union of those of the clients. The val loss chooses
  the round of `best.pt`; `last.pt` is the model after the last round, the one AGRIFOLD reports.
- The class weights use the per-class counts of the clients: the clients share only 7 numbers, not the images.
- FedProx uses the squared norm, as in the original definition. AGRIFOLD sums the non-squared norms.
- In SCAFFOLD the client control variates start from zero. In AGRIFOLD they start as a copy of the weights. About
  540 MB of RAM per client are needed.

`history.csv` has one row per round, with the `epoch` column equal to the round. `clients_history.csv` has, for every
round and client, the local train loss and the loss and accuracy of the global model on that client's val set. The
per-client plots:

| File | What it shows |
|---|---|
| `clients_curves.png` | one panel per client, same scale: local train loss (blue) and loss of the global model on the client's val set (orange), round by round, with the val accuracy at the checkpoint in the title. Rewritten at every round |
| `eval_<split>/per_client.png` | final accuracy per client with the 95% interval; the dashed line is the overall accuracy, i.e. the weighted mean of AGRIFOLD |

How to read them: a client whose blue curve is much higher than the others is a client the global model cannot
follow, because its updates are lost in the mean. If the orange curve goes up while the blue one goes down, the model
learns the data of that client but does not generalise to its val images. For the centralised runs `plots.py` makes
`per_source.png`, the same plot per source, so it can be compared with the federated one. The metrics per source and
class are in `eval_test/per_group.csv`, group `client`.

```bash
python3 training/plots.py training/runs/<run>   # regenerates all plots from the CSVs, also on the server, without GPU
```

## Plots

| File | What it shows |
|---|---|
| `training_curves.png` | val loss, accuracy and macro-F1/balanced accuracy per epoch; dashed line = epoch of the checkpoint. Rewritten at every epoch: open it during training to see how it goes |
| `eval_<split>/confusion.png` | confusion matrix normalised by row (diagonal = recall), with the counts |
| `eval_<split>/per_class.png` | recall and precision per class with the 95% interval |
| `eval_test/gradcam.png` | for each true class up to 4 test images (half errors, if any), with in orange the region that pushed towards the predicted class |

How to read the curves: if the val loss goes up while the train loss goes down, the model is memorising
(overfitting); if both go down and training has stopped, more patience or a higher learning rate is needed.

`evaluate.py` also works on runs made on another machine (e.g. the training server): if the root saved in the config
does not exist, it uses the one that contains `training/`, or the one given with `--root`.

A VGG16-ECA checkpoint weighs about 540 MB. Real training needs a GPU with at least 8 GB free.

## What stays from AGRIFOLD and what changes

The architecture (ImageNet VGG16 with an ECA module, k=3, after each of the 5 blocks), the default optimiser
(SGD, lr 1e-4, momentum 0.9), the white border up to a square and the patience of 10 epochs stay the same.

The errors of the AGRIFOLD repository and the missing parts change:

- **Input**: RGB with the ImageNet mean and standard deviation, i.e. what the pretrained weights expect.
  AGRIFOLD passes BGR (OpenCV) normalised min-max image by image.
- **Augmentation** on the train set: random crop, flips, rotations and slight colour changes.
  AGRIFOLD has none.
- **Split**: the one from `make_splits.py`, which keeps groups and burst shots together. AGRIFOLD splits at random
  photo by photo.
- **Validation**: chooses the checkpoint and stops training, looking at the weighted loss (`--monitor`): the val
  macro-F1 fluctuates too much with 2 images of sharka and 2 of brown spot. The test set is used only at the end.
  In AGRIFOLD the validation set is empty.
- **Weighted cross-entropy** with 1/√n (`--class-weights`): brown spot has 21 train images, healthy 814.
- **Heatmaps**: per-class Grad-CAM. In AGRIFOLD they are the channel mean of the last ECA and do not depend on the
  class.

## Metrics

Every number has a 95% interval:

- per class, host, organ and client: Wilson interval;
- overall (accuracy, balanced accuracy, macro-F1): bootstrap stratified by true class.

With 3 test images, as for sharka and brown spot, the recall interval goes from about 0.06 to 0.94.
This is the limit of per-disease accuracy that the project asks to document.

`per_group.csv` per client also serves to check shortcuts. PSA and brown spot come almost only from a few sources
(Roboflow, figures from articles, theses), so the model can learn the source instead of the symptom.
