#!/usr/bin/env python3
"""Recomputes from the data every number of the Data section of the paper (paper/s3_data.tex and the introduction)
and compares it with the written one. Prints one line per check, OK or MISMATCH, and the mismatches at the end.
Sources: training/cv/assignment.csv and fold<k>.csv; licences from the license column of the predictions of the
5 CV folds of DINOv2 SCAFFOLD (they cover the 3161 images); label provenance from
training/label_provenance/per_image.csv. CPU only.
Usage, from the repository root:  python training/paper/check_data.py"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
CV = os.path.join(TRAINING, "cv")
AB = {"healthy": "H", "brown_rot": "BR", "leaf_curl": "LC", "scab": "Sc", "sharka": "Sh", "psa": "PSA",
      "brown_spot": "BS"}
ORD = list(AB)
A = pd.read_csv(os.path.join(CV, "assignment.csv"))
P = pd.concat(pd.read_csv(f, usecols=["sha256", "license"]) for f in
              glob.glob(os.path.join(TRAINING, "runs", "*_dinov2_vits14_cv_f[0-4]_scaffold_*", "eval_test", "predictions.csv")))
assert P.sha256.is_unique and len(P) == len(A)
A = A.merge(P, on="sha256")
O = pd.read_csv(os.path.join(TRAINING, "label_provenance", "per_image.csv"))
results = []


def chk(what, computed, written):
    ok = computed == written
    results.append((what, ok))
    print(f"{'OK      ' if ok else 'MISMATCH'}  {what}: computed {computed!r}, written {written!r}")


def lic(s):
    s = str(s)
    if s == "unknown":
        return "not stated"
    if s == "PD":
        return "Public domain"
    if s.startswith("CC0"):
        return "CC0"
    if s.startswith("CC-"):
        parts = [p for p in s.split("-")[1:] if not p[0].isdigit() and p != "US"]
        return "CC " + "-".join(parts)
    return s


# ------------------------------------------------ totals and text
chk("images", len(A), 3161)
chk("sources", A.client.nunique(), 13)
chk("clients", A.fl_client.nunique(), 10)
rare = A.label.isin(["sharka", "psa", "brown_spot"])
chk("share of the 3 rare classes (intro, %)", round(100 * rare.mean(), 1), 7.9)

# ------------------------------------------------ Table tab:sources
WRITTEN = {  # source: (images, classes, licences)
    "inaturalist": (878, "H, BR, LC, Sc, Sh, PSA", {"CC0", "CC BY", "CC BY-NC"}),
    "peach": (599, "H, BR, LC", {"not stated"}),
    "plantseg": (369, "BR, LC, Sc, Sh", {"CC BY-NC", "CC0"}),
    "nzdl": (339, "H, PSA", {"Apache-2.0"}),
    "applescabfds": (274, "H, Sc", {"CC BY-NC-ND"}),
    "roboflow_kiwi": (249, "H, PSA", {"not stated"}),  # "Not verifiable" in the text
    "diamos": (138, "H", {"CC BY"}),
    "bugwood": (107, "BR, Sh", {"CC BY", "CC BY-NC"}),
    "plantdoc": (106, "H, Sc, Sh", {"CC BY"}),
    "figure_cc_by": (70, "H, Sh, PSA, BS", {"CC BY"}),
    "theses_oa": (17, "H, Sc, BS", {"CC BY-NC-SA"}),
    "wikimedia_commons": (11, "Sh, PSA, BS", {"Public domain", "CC BY", "CC BY-SA"}),
    "plantseg_v2": (4, "Sh", {"CC BY-NC-ND"}),
}
chk("sources in the table of sources", sorted(WRITTEN), sorted(A.client.unique()))
for f, (n, cl, li) in WRITTEN.items():
    g = A[A.client == f]
    chk(f"{f}: images", len(g), n)
    chk(f"{f}: classes", ", ".join(AB[c] for c in ORD if (g.label == c).any()), cl)
    chk(f"{f}: licences", sorted({lic(x) for x in g.license}), sorted(li))
nc = A.license.map(lic).str.contains("NC")
chk("images with a non-commercial licence", int(nc.sum()), 905)
chk("images without a stated or verifiable licence", int((A.license.map(lic) == "not stated").sum()), 848)

# ------------------------------------------------ Table tab:hosts and text on the hosts
OSP = {"peach": "Peach", "kiwi": "Kiwifruit", "apple": "Apple", "pear": "Pear", "plum": "Plum", "cherry": "Cherry",
       "apricot": "Apricot", "almond": "Almond", "unknown": "Unknown"}
HOSTS = {"Peach": [449, 272, 414, 0, 6, 0, 0, 1141], "Kiwifruit": [574, 0, 0, 0, 0, 170, 0, 744],
         "Apple": [192, 0, 0, 376, 0, 0, 0, 568], "Pear": [175, 0, 0, 6, 0, 0, 26, 207],
         "Plum": [93, 75, 0, 0, 38, 0, 0, 206], "Cherry": [94, 41, 0, 0, 0, 0, 0, 135],
         "Apricot": [68, 14, 0, 0, 8, 0, 0, 90], "Almond": [0, 0, 11, 0, 0, 0, 0, 11],
         "Unknown": [0, 52, 6, 0, 1, 0, 0, 59], "Total": [1645, 454, 431, 382, 53, 170, 26, 3161]}
ho = A.assign(o=A.host.fillna("unknown").map(OSP)).pipe(lambda d: pd.crosstab(d.o, d.label)).reindex(columns=ORD, fill_value=0)
ho["Total"] = ho.sum(axis=1)
ho.loc["Total"] = ho.sum()
for h, v in HOSTS.items():
    chk(f"host {h}: H BR LC Sc Sh PSA BS Total", [int(x) for x in ho.loc[h]], v)
org = A.organ.value_counts()
chk("images of leaves / fruits (that organ only)", [int(org["leaf"]), int(org["fruit"])], [1413, 1103])
sf = A.background.value_counts()
chk("field / laboratory / composite", [int(sf["field"]), int(sf["lab"]), int(sf["composite"])], [2954, 181, 26])

# ------------------------------------------------ Label provenance
print("label provenance, columns:", list(O.columns))
col = "origin" if "origin" in O.columns else [c for c in O.columns if "orig" in c.lower()][0]
oo = O.set_index("sha256")[col].reindex(A.sha256)
assert oo.notna().all()
A["orig"] = oo.to_numpy()
cnt = A.orig.value_counts()
chk("labels: authors / iNaturalist / assigned / changed", [int(cnt.get(k, 0)) for k in "ABCD"], [2061, 877, 221, 2])
chk("source labels (A+B) and share %", [int(cnt.get("A", 0) + cnt.get("B", 0)),
                                             round(100 * (cnt.get("A", 0) + cnt.get("B", 0)) / len(A), 1)], [2938, 92.9])
chk("brown spot labelled by the authors", [int(((A.label == "brown_spot") & (A.orig == "A")).sum()),
                                             int((A.label == "brown_spot").sum())], [26, 26])
chk("PSA labelled by the authors", [int(((A.label == "psa") & (A.orig == "A")).sum()), int((A.label == "psa").sum())],
    [168, 170])
chk("sharka labelled by the authors or by iNaturalist",
    [int(((A.label == "sharka") & A.orig.isin(["A", "B"])).sum()), int((A.label == "sharka").sum())], [52, 53])
chk("labels changed in the visual review: final classes", sorted(A[A.orig == "D"].label.map(AB)), sorted(["LC", "Sh"]))

# ------------------------------------------------ Groups
g = A.groupby("split_group")
dim = g.size()
chk("groups", len(dim), 1956)
chk("images alone in their group", int((dim == 1).sum()), 1604)
chk("groups of 2 or more / images", [int((dim >= 2).sum()), int(dim[dim >= 2].sum())], [352, 1557])
big = dim.idxmax()
chk("largest group: images, class, source", [int(dim.max()), A[A.split_group == big].label.unique().tolist(),
                                                   A[A.split_group == big].client.unique().tolist()],
    [74, ["healthy"], ["peach"]])
chk("groups of the 599 peach images", A[A.client == "peach"].split_group.nunique(), 121)
chk("groups spanning two sources", int((g.client.nunique() > 1).sum()), 0)

# ------------------------------------------------ Partition and Table tab:clients
NAMES = {"inaturalist": "iNaturalist", "peach": "PeachDiseaseVisionDB", "plantseg": "PlantSeg", "nzdl": "NZDLPlantDisease-v1",
        "applescabfds": "AppleScabFDs", "roboflow_kiwi": "Roboflow kiwifruit", "diamos": "DiaMOS Plant", "bugwood": "Bugwood",
        "plantdoc": "PlantDoc", "further_sources": "Minor sources"}
CLIENTS = {"iNaturalist": [505, 149, 198, 21, 3, 2, 0, 878], "PeachDiseaseVisionDB": [378, 93, 128, 0, 0, 0, 0, 599],
           "PlantSeg": [0, 116, 105, 127, 25, 0, 0, 373], "NZDLPlantDisease-v1": [262, 0, 0, 0, 0, 77, 0, 339],
           "AppleScabFDs": [85, 0, 0, 189, 0, 0, 0, 274], "Roboflow kiwifruit": [212, 0, 0, 0, 0, 37, 0, 249],
           "DiaMOS Plant": [138, 0, 0, 0, 0, 0, 0, 138], "Bugwood": [0, 96, 0, 0, 11, 0, 0, 107],
           "PlantDoc": [62, 0, 0, 43, 1, 0, 0, 106], "Minor sources": [3, 0, 0, 2, 13, 54, 26, 98],
           "Total": [1645, 454, 431, 382, 53, 170, 26, 3161]}
ct = pd.crosstab(A.fl_client.map(NAMES), A.label).reindex(columns=ORD, fill_value=0)
ct["Total"] = ct.sum(axis=1)
ct.loc["Total"] = ct.sum()
for c, v in CLIENTS.items():
    chk(f"client {c}: H BR LC Sc Sh PSA BS Total", [int(x) for x in ct.loc[c]], v)
chk("images of the minor sources", int((A.fl_client == "further_sources").sum()), 98)
chk("smallest and largest client", [int(ct.Total.drop("Total").min()), int(ct.Total.drop("Total").max())], [98, 878])
ncl = (ct.drop(index="Total", columns="Total") > 0).sum(axis=1)
chk("clients with 6 classes", sorted(ncl[ncl == 6].index), ["iNaturalist"])
chk("clients with 2 classes (how many)", int((ncl == 2).sum()), 4)
chk("clients with a single class", sorted(ncl[ncl == 1].index), ["DiaMOS Plant"])
chk("clients with brown spot", sorted(ct.index[(ct.brown_spot > 0) & (ct.index != "Total")]), ["Minor sources"])
chk("clients with PSA (how many)", int((ct.psa.drop("Total") > 0).sum()), 4)
chk("clients with sharka (number), max", [int((ct.sharka.drop("Total") > 0).sum()), int(ct.sharka.drop("Total").max())],
    [5, 25])
quote = []
for k in range(5):
    f = pd.read_csv(os.path.join(CV, f"fold{k}.csv")).merge(A[["sha256", "fl_client"]], on="sha256")
    tr = f[f.split == "train"]
    quote.append(round(100 * (tr.fl_client == "further_sources").mean(), 1))
print("share of the minor sources in train per fold (%):", quote)
chk("share of the minor sources in train, min-max (%)", [min(quote), max(quote)], [3.0, 3.3])

different = [c for c, ok in results if not ok]
print(f"\n{len(results)} checks, {len(different)} mismatches")
for c in different:
    print("  -", c)
