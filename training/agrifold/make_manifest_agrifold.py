#!/usr/bin/env python3
"""Client manifests of AGRIFOLD (ESWA 2025) for the replication ("AGRIFOLD data"
in agrifold_data/README.md).

One manifest per client in agrifold_data/<client>_manifest.csv, with the columns read by
training/data.py (load_records). Classes: the 10 of AGRIFOLD (Dictionary_creation.py of the AGRIFOLD authors'
repository), in lower case. Class selection as in the AGRIFOLD paper (sec. 5.1); where the paper and the repository
are not enough, the choice is written below (HMAP).

Split: for each (client, class, crop) 70% train as in AGRIFOLD (create_test.py: train_test_split with
random_state 42); the remaining 30% goes one third to val and two thirds to test (70/10/20), because our
script selects the checkpoint on val. Split by photo, as in AGRIFOLD.

PlantVillage: the version with augmentation (61 486 images, the one cited by the AGRIFOLD paper). The column
pv_original says whether the image is also in the version without augmentation (same SHA-256): it is used for the
analysis of augmented copies shared between train and test.

Usage:  python make_manifest_agrifold.py [--root agrifold_data]"""
import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["healthy", "late_blight", "early_blight", "bacterial_spot", "powdery_mildew", "black_rot", "rust",
          "brown_spot", "yellow", "mosaic"]
EST = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
PV = ("plantvillage/extracted/Data for Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional "
      "Neural Network/Plant_leaf_diseases_dataset_with_augmentation/Plant_leave_diseases_dataset_with_augmentation")
PV_WITHOUT = PV.replace("with_augmentation", "without_augmentation")
PV_CLASSES = {"Bacterial_spot": "bacterial_spot", "Black_rot": "black_rot", "Early_blight": "early_blight",
             "Late_blight": "late_blight", "Tomato_mosaic_virus": "mosaic", "Powdery_mildew": "powdery_mildew",
             "Tomato_Yellow_Leaf_Curl_Virus": "yellow", "healthy": "healthy"}
TW = "tomato_leaves/extracted/Dataset of Tomato Leaves/taiwan/taiwan/Preprocessed data"
IA = "indigenous_apple/extracted/Indigenous Dataset for Apple Leaf Disease Detection and Classification"
SLI = "sugarcane_leaf_image/extracted/Sugarcane Leaf Image Dataset"
SLD = "sugarcane_leaf_disease/extracted/Sugarcane Leaf Disease Dataset/Sugarcane Leaf Disease Dataset/Sugarcane Leaf Disease Dataset"
# AGRIFOLD client (Table 2) -> (name, dataset, licence, [(folder, class, crop)])
HMAP = {
    1: ("c01_plantvillage", "PlantVillage (Pandian & Gopal 2019, with augmentation)", "CC0-1.0", None),
    2: ("c02_potato_leaf", "Potato Leaf (Tilahun 2020)", "CC-BY-4.0",
        [("potato_tilahun/extracted/Local/Local/Healthy", "healthy", "potato"),
         ("potato_tilahun/extracted/Local/Local/Late Blight", "late_blight", "potato")]),
    # 3: Potato Disease Leaf Dataset (Kaggle): not available
    4: ("c04_tomato_leaves", "Dataset of Tomato Leaves (Huang & Chang 2020), taiwan part, Preprocessed data", "CC-BY-4.0",
        [(f"{TW}/{s}/{c}", k, "tomato") for s in ("Train", "Test")
         for c, k in (("Bacterial spot", "bacterial_spot"), ("Late blight", "late_blight"),
                      ("powdery mildew", "powdery_mildew"), ("health", "healthy"))]),
    # 5: original PlantDoc: not available (only the cleaned version used in this study is)
    6: ("c06_apple_tree_segm", "Apple Tree Leaf Disease Segmentation (Feng & Chao 2022)", "CC-BY-NC-SA-4.0",
        [(f"apple_tree_leaf_segm/extracted/ATLDSD/{c}/image", k, "apple")
         for c, k in (("Healthy leaf", "healthy"), ("Rust", "rust"), ("Brown spot", "brown_spot"))]),
    # 7: Corn Leaf Disease (Kaggle): not available
    8: ("c08_indigenous_apple", "Indigenous Dataset for Apple Leaf Disease (Yatoo & Sharma 2024)", "CC-BY-4.0",
        [(f"{IA}/{s}/{c}", k, "apple") for s in ("Train_Set", "Test_Set")
         for c, k in (("Healthy", "healthy"), ("Apple_Mosaic", "mosaic"))]),
    9: ("c09_jmuben3", "JMuBEN 3 (Jepkoech et al. 2023)", "CC-BY-4.0",
        [("jmuben3/extracted/JMuBEN 3/New folder.1", "rust", "coffee")]),
    10: ("c10_rice", "Rice Leaf Disease Image Samples (Sethy et al. 2020)", "CC-BY-4.0",
         [("rice_leaf_disease/extracted/Rice Leaf Disease Image Samples/Rice Leaf Disease Images/Rice Leaf Disease Images/Brownspot",
           "brown_spot", "rice")]),
    11: ("c11_sugarcane_image", "Sugarcane Leaf Image Dataset (Thite et al. 2023)", "CC-BY-4.0",
         [(f"{SLI}/Diseases/Diseases/Brown Spot", "brown_spot", "sugarcane"),
          (f"{SLI}/Diseases/Diseases/Yellow Leaf", "yellow", "sugarcane"),
          (f"{SLI}/Healthy Leaves/Healthy Leaves", "healthy", "sugarcane")]),
    12: ("c12_sugarcane_disease", "Sugarcane Leaf Disease (Daphal & Koli 2022)", "CC-BY-4.0",
         [(f"{SLD}/{c}", k, "sugarcane") for c, k in (("Healthy", "healthy"), ("Mosaic", "mosaic"), ("Rust", "rust"),
                                                     ("Yellow", "yellow"))]),
}


def folders_pv(root):
    out = []
    for d in sorted(os.listdir(os.path.join(root, PV))):
        if "___" not in d:
            continue
        crop, disease = d.split("___", 1)
        if disease in PV_CLASSES:
            out.append((f"{PV}/{d}", PV_CLASSES[disease], crop.lower().replace(",_", "_")))
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("AGRIFOLD_DATA", "agrifold_data"))
    a = ap.parse_args()
    R = a.root
    rows = []
    for n, (client, dataset, lic, cart) in HMAP.items():
        for rel, class_name, crop in (folders_pv(R) if cart is None else cart):
            assert class_name in CLASSES, class_name
            files = sorted(f for f in os.listdir(os.path.join(R, rel)) if f.lower().endswith(EST))
            assert files, rel
            rows += [dict(client=client, n_agrifold=n, dataset=dataset, local_path=f"{rel}/{f}", label=class_name,
                           host=crop, license=lic) for f in files]
    df = pd.DataFrame(rows)
    with ProcessPoolExecutor(16) as ex:
        df["sha256"] = list(ex.map(sha, [os.path.join(R, p) for p in df.local_path], chunksize=256))
    without = os.path.join(R, PV_WITHOUT)
    with ProcessPoolExecutor(16) as ex:
        orig = set(ex.map(sha, [os.path.join(without, d, f) for d in os.listdir(without) for f in os.listdir(os.path.join(without, d))],
                          chunksize=256))
    df["pv_original"] = (df.client == "c01_plantvillage") & df.sha256.isin(orig)
    # exact duplicates: within the same client the first copy is kept (as anyone training would do); across
    # different clients they are reported and kept (they are different sources)
    inside = df.duplicated(["client", "sha256"])
    print(f"exact copies within the same client removed: {int(inside.sum())}")
    df = df[~inside].copy()
    across = df.sha256.duplicated(keep=False)
    print(f"identical images in different clients: {int(across.sum())} rows")
    df["split"] = ""
    for _, g in df.groupby(["client", "label", "host"]):
        idx = list(g.index)
        if len(idx) < 4:
            df.loc[idx, "split"] = "train"
            continue
        tr, rest = train_test_split(idx, train_size=0.7, random_state=42)
        va, te = train_test_split(rest, train_size=1 / 3, random_state=42)
        df.loc[tr, "split"], df.loc[va, "split"], df.loc[te, "split"] = "train", "val", "test"
    df["sha256_single"] = ~df.sha256.duplicated(keep=False)
    # columns of data.py; SHA-256 values repeated across different clients are not accepted by load_records: the
    # second copy is removed and counted
    dup = df.sha256.duplicated()
    print(f"copies removed because identical to an image of another client: {int(dup.sum())}")
    df = df[~dup]
    out = df.assign(reviewed_disease=df.label, organ="leaf", split_saw=df.split, training_only="",
                    split_group=df.sha256.str[:12])
    cols = ["client", "dataset", "local_path", "sha256", "reviewed_disease", "host", "organ", "split_saw",
            "training_only", "split_group", "license", "n_agrifold", "pv_original"]
    for c, g in out.groupby("client"):
        g[cols].to_csv(os.path.join(R, f"{c}_manifest.csv"), index=False)
    t = pd.crosstab([out.client, out.label], out.split_saw, margins=True)
    print(t.to_string())
    with open(os.path.join(R, "counts_manifest.md"), "w") as f:
        f.write("# AGRIFOLD manifest: images per client, class and split\n\n```\n" + t.to_string() + "\n```\n")


if __name__ == "__main__":
    main()
