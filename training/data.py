"""Manifest reading and PyTorch Dataset for the extended AGRIFOLD classifier.

Every manifest (<client>_manifest.csv and plantseg_Metadata_clean.csv) has the common columns client, local_path,
sha256, reviewed_disease, host, organ, split_saw, training_only, split_group. Only the rows with split_saw in
train/val/test are used here: the split and the exclusions are decided by scripts/make_splits.py and must not be
redone in training (AGRIFOLD splits at random photo by photo, this code does not).

Interactive use:
    from data import load_records, CLASSES
    df = load_records("..")             # repository root
    df.groupby(["split", "label"]).size()
"""

import glob
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# Fixed order: the class index stays the same from one run to another (and across federated clients).
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
SPLITS = ("train", "val", "test")

COLUMNS = ["client", "dataset", "local_path", "sha256", "reviewed_disease", "host", "organ",
           "split_saw", "training_only", "split_group", "license"]

# Normalisation of the torchvision ImageNet weights (RGB input in [0,1]).
# AGRIFOLD uses BGR with per-image min-max: here we follow what the pretrained weights expect.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def manifest_paths(root):
    paths = sorted(glob.glob(os.path.join(root, "*_manifest.csv")))
    plantseg = os.path.join(root, "plantseg_Metadata_clean.csv")
    if os.path.exists(plantseg):
        paths.append(plantseg)
    return paths


# Host constraint (--host-mask): on which plants each disease can appear. Agronomic table, not derived from the
# data set (e.g. brown rot of pome fruits exists even though the data set has none): to be validated by a plant
# pathologist. healthy applies to all; a host not in the table (or "unknown") constrains nothing.
PRUNUS = {"peach", "apricot", "cherry", "plum", "almond"}
HOSTS_BY_CLASS = {
    "brown_rot": PRUNUS | {"apple", "pear"},  # Monilinia laxa / fructicola / fructigena
    "leaf_curl": {"peach", "almond"},           # Taphrina deformans
    "scab": {"apple", "pear"},     # Venturia inaequalis / pyrina
    "sharka": PRUNUS,                       # Plum pox virus
    "psa": {"kiwi"},                        # Pseudomonas syringae pv. actinidiae
    "brown_spot": {"pear"},           # Stemphylium vesicarium
}
KNOWN_HOSTS = set().union(*HOSTS_BY_CLASS.values())


def host_mask(df, classes):
    """Boolean matrix (images x classes): True where the class is possible for the host of the image."""
    hosts = df.host.fillna("").to_numpy()
    known = np.isin(hosts, list(KNOWN_HOSTS))
    mask = np.ones((len(df), len(classes)), dtype=bool)
    for j, c in enumerate(classes):
        if c in HOSTS_BY_CLASS:
            mask[:, j] = ~known | np.isin(hosts, list(HOSTS_BY_CLASS[c]))
    return mask


def parse_classes(spec):
    """"healthy,brown_rot,..." -> list in the order of CLASSES (the index of a class depends only on which classes
    are present, not on the order in which they are written). None or "" -> all."""
    if not spec:
        return list(CLASSES)
    asked = [c.strip() for c in spec.split(",") if c.strip()]
    unknown = sorted(set(asked) - set(CLASSES))
    if unknown:
        raise ValueError(f"unknown classes {unknown}; the valid ones are {CLASSES}")
    if len(set(asked)) < 2:
        raise ValueError("at least 2 classes are needed")
    return [c for c in CLASSES if c in asked]


def load_records(root, classes=CLASSES, split_file=None):
    """All usable images, one row per image, with columns label (name) and y (index in classes).

    With a subset of classes the images of the excluded classes stay in the result with y = -1: the training code
    removes them (df[df.y >= 0]) and can use them to see what the model answers when faced with a disease it does
    not know."""
    frames = []
    if not manifest_paths(root):
        raise FileNotFoundError(f"no manifest in {root}: give the repository root")
    for path in manifest_paths(root):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df = df.loc[:, ~df.columns.duplicated()]
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{os.path.basename(path)}: missing columns {missing}")
        df = df[COLUMNS]
        frames.append(df[df.split_saw.isin(SPLITS)])
    df = pd.concat(frames, ignore_index=True)

    unknown = sorted(set(df.reviewed_disease) - set(CLASSES))
    if unknown:
        # make_splits.py excludes everything that is not one of the 6 diseases or healthy: if this happens, the
        # manifests were modified without re-running it.
        raise ValueError(f"labels outside the classes in usable splits: {unknown} (re-run make_splits.py)")
    dup = df.sha256.duplicated(keep=False)
    if dup.any():
        raise ValueError(f"{dup.sum()} rows with a repeated SHA-256 across the manifests")

    df = df.rename(columns={"reviewed_disease": "label", "split_saw": "split"})
    if split_file:
        # Alternative split (e.g. the cross-validation folds): CSV with sha256 and split
        # (train, val, test, or heldout = image not used). The manifests do not change.
        alt = pd.read_csv(split_file, dtype=str, keep_default_na=False)
        if alt.sha256.duplicated().any():
            raise ValueError(f"{split_file}: repeated SHA-256")
        new = df.sha256.map(alt.set_index("sha256").split)
        if new.isna().any():
            raise ValueError(f"{split_file}: {new.isna().sum()} usable images of the manifests are missing")
        if not new.isin(SPLITS + ("heldout",)).all():
            raise ValueError(f"{split_file}: invalid splits {sorted(set(new) - set(SPLITS) - {'heldout'})}")
        df["split"] = new
        df = df[df.split.isin(SPLITS)]
    df["y"] = df.label.map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int)
    df["path"] = [os.path.join(root, p) for p in df.local_path]
    return df.reset_index(drop=True)


def subsample(df, per_class, seed=0):
    """At most per_class images per (split, class): only for quick tests."""
    # Shuffles and then takes the first per_class of each group. groupby().apply() is avoided because recent pandas
    # versions drop the grouping columns (split, label) that the code below needs.
    return (df.sample(frac=1, random_state=seed)
              .groupby(["split", "label"]).head(per_class)
              .reset_index(drop=True))


def pad_to_square(img, fill=(255, 255, 255)):
    """White border up to a square, as in the AGRIFOLD preprocessing: resizing does not distort the image and
    the centre crop does not cut away the symptom."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    out = Image.new("RGB", (side, side), fill)
    out.paste(img, ((side - w) // 2, (side - h) // 2))
    return out


def open_image(path, size=None):
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    img = pad_to_square(img)
    if size:
        img = img.resize((size, size), Image.LANCZOS)
    return img


def build_transforms(image_size=224, train=True):
    from torchvision import transforms as T

    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((image_size, image_size)), *norm])
    # Leaves, fruits and shoots have no orientation: flips and rotations are safe. Colour is changed only
    # slightly, because yellowing and spots are the symptom itself.
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(30, fill=255)], p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        *norm,
    ])


class SawDataset:
    """PyTorch Dataset over a subset of load_records().

    cache_size: if set, the images are read only once and kept in RAM already squared and resized to that side
    (useful when the data set is mounted over the network: ~200 KB per image at 256 px).
    masks: if given (host_mask), each item is (image, class, possible classes) instead of (image, class).
    """

    def __init__(self, df, transform, cache_size=None, masks=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.cache_size = cache_size
        self.masks = masks
        self._cache = {}

    def preload(self, threads=8):
        """Fills the cache before the DataLoader is created: the workers inherit it instead of each making its own
        copy."""
        from concurrent.futures import ThreadPoolExecutor

        if not self.cache_size:
            return
        todo = [i for i in range(len(self)) if i not in self._cache]
        with ThreadPoolExecutor(threads) as ex:
            for i, arr in zip(todo, ex.map(lambda i: np.asarray(open_image(self.df.path[i], self.cache_size)), todo)):
                self._cache[i] = arr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self.cache_size:
            if i not in self._cache:
                self._cache[i] = np.asarray(open_image(self.df.path[i], self.cache_size))
            img = Image.fromarray(self._cache[i])
        else:
            img = open_image(self.df.path[i])
        if self.masks is not None:
            return self.transform(img), int(self.df.y[i]), self.masks[i]
        return self.transform(img), int(self.df.y[i])


def class_weights(df, n_classes, mode="sqrt"):
    """Cross-entropy weights from the train frequencies. "inv" = 1/n, "sqrt" = 1/sqrt(n), "none" = 1.
    With 21 brown spot images against 814 healthy ones, "inv" gives a 39 times larger weight and makes training
    unstable; "sqrt" (about 6 times) is the default compromise."""
    counts = np.bincount(df.y, minlength=n_classes).astype(float)
    if mode == "none":
        w = np.ones(n_classes)
    elif mode == "inv":
        w = 1.0 / np.maximum(counts, 1)
    elif mode == "sqrt":
        w = 1.0 / np.sqrt(np.maximum(counts, 1))
    else:
        raise ValueError(mode)
    w[counts == 0] = 0.0
    return w * (counts > 0).sum() / w.sum()
