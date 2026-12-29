#!/usr/bin/env python3
"""Near duplicates and search for new images for the data set.

1. Duplicates: computes two perceptual hashes (pHash and dHash, also on the mirrored image) for every
   image of the manifests, finds the near-identical pairs and groups them. Reports the groups that
   cross the splits (train/test leakage), that join different data sets or that have different
   labels, and counts the independent images per disease.
2. External sources: lists the public data sets found (SOURCES), searches the downloaded folders for
   images of the target diseases (--scan) and queries iNaturalist for openly licensed photos
   (--inat). Every candidate is compared with the images we already have.

Command-line use (the output goes to audit/duplicates unless --out is given):
    python3 scripts/dedup_and_search.py
    python3 scripts/dedup_and_search.py --sheets --write-manifests
    python3 scripts/dedup_and_search.py --scan ~/Downloads/plant-pathology-2021 ~/Downloads/DiaMOS
    python3 scripts/dedup_and_search.py --inat --inat-place 97391        # 97391 = Europe

To enlarge the data set (every external source becomes a client with its own folder):
    python3 scripts/dedup_and_search.py --inat --inat-place 97391 --inat-licenses cc0,cc-by --download --import
    python3 scripts/dedup_and_search.py --scan /path/AppleScabFDs --host apple --import
    python3 scripts/dedup_and_search.py --inat-healthy --inat-place 97391 --inat-licenses cc0,cc-by --download --import
  (--inat-healthy: healthy plants of the hosts without healthy images, one photo per observation; can be restricted, e.g. --inat-healthy pear kiwi)
    python3 scripts/dedup_and_search.py --inat-healthy peach plum cherry --inat-phenology flowers --inat-healthy-max 30 \
        --inat-place 97391 --inat-licenses cc0,cc-by --download --import --max-per-class 2000
  (--inat-phenology flowers/fruits/none: healthy images precisely on the organs where the disease occurs, from the iNaturalist annotation)
  Non-duplicate, usable images are copied to <root>/<client>/<disease>/ and added to
  <root>/<client>_manifest.csv (client = "inaturalist" or the name of the scanned folder, in lower case).
  For each client at most --max-per-class images per disease are added (default 400), chosen at random
  in a reproducible way. The folders peach/ and plantseg/ are never touched. Running again is safe: images already imported
  are marked "already_present" and are not copied again.
  After the import and the visual review: python3 scripts/standardize_metadata.py (ISO country, SPDX licences,
  common columns) and python3 scripts/make_splits.py.

Interactive use (IPython, Jupyter, VS Code Interactive Window):
    %run scripts/dedup_and_search.py
    res = main(["--inat", "--scan", "/path/dataset"])
    res["groups"], res["independent"], res["candidates"]

--inat writes only the list of photos (URL, licence, author): the images are downloaded only with
--download. The candidates must still be reviewed by eye before entering the manifests: the labels
of the external data sets and of iNaturalist do not always state the host and are sometimes wrong.

Requires Pillow for the hashes; the rest is standard library.
"""

import argparse
import collections
import csv
import datetime
import html
import json
import math
import os
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None

_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
for _p in (_here, os.path.join(_here, "scripts")):
    if os.path.exists(os.path.join(_p, "check_dataset.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
from check_dataset import (TARGETS, default_root, in_interactive, load_records, read_csv,  # noqa: E402
                           sha256_of, write_csv)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Public data sets found. "licence" must be checked on the official page before use:
# where it says "to be verified" we read it only on a mirror or did not find it.
SOURCES = [
    {"name": "Plant Pathology 2021 (FGVC8)", "diseases": "scab", "hosts": "apple", "organs": "leaf",
     "images": "~18.600 (all classes)", "background": "field", "licence": "to be verified (Kaggle competition rules)",
     "url": "https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8",
     "note": "Cornell, NY apple orchards. Class 'scab', also multi-label with frog_eye/rust: use only single 'scab'. "
             "Mirror: huggingface.co/datasets/timm/plant-pathology-2021"},
    {"name": "Plant Pathology 2020 (FGVC7)", "diseases": "scab", "hosts": "apple", "organs": "leaf",
     "images": "~3.600 (all classes)", "background": "field", "licence": "to be verified (Kaggle competition rules)",
     "url": "https://arxiv.org/abs/2004.11958",
     "note": "Same group as the 2021 one: many images are in both, deduplicate between the two."},
    {"name": "AppleScabLDs / AppleScabFDs", "diseases": "scab", "hosts": "apple", "organs": "leaf;fruit",
     "images": "to be verified", "background": "field", "licence": "to be verified (Kaggle)",
     "url": "https://paperswithcode.com/dataset/applescabfds",
     "note": "Latvia (LatHort), folders Healthy/Scab. Only source found with scab on fruit. "
             "Kodors et al. 2021, Agronomy Research, doi 10.15159/AR.21.045"},
    {"name": "AppleScab-LT", "diseases": "scab", "hosts": "apple", "organs": "leaf",
     "images": "2.101 (21 sequences)", "background": "field", "licence": "to be verified (access not stated)",
     "url": "https://arxiv.org/abs/2608.14235",
     "note": "Preprint: same leaves photographed over time, hence many near-duplicates within each sequence."},
    {"name": "PlantDoc", "diseases": "scab", "hosts": "apple", "organs": "leaf",
     "images": "~90 'Apple Scab Leaf'", "background": "field/web", "licence": "CC BY 4.0 (from mirror, to be verified)",
     "url": "https://github.com/pratikkayal/PlantDoc-Dataset",
     "note": "Web images: possible overlaps with PlantSeg, the duplicate check finds them."},
    {"name": "iNaturalist", "diseases": "leaf_curl;brown_rot;scab", "hosts": "to be verified for each photo",
     "organs": "mixed", "images": "photos CC0/CC-BY/CC-BY-NC: T. deformans 2.132, Monilinia 2.048, "
     "V. inaequalis 1.623, V. pyrina 60, Plum pox virus 4", "background": "field",
     "licence": "for each photo: CC0, CC-BY, CC-BY-NC", "url": "https://www.inaturalist.org",
     "note": "Use --inat. Grade 'research' = species confirmed by other users, host not given: "
             "M. fructigena is almost always on apple/pear, T. deformans also on almond."},
    {"name": "DiaMOS Plant", "diseases": "no target disease (pear)", "hosts": "pear", "organs": "leaf;fruit",
     "images": "3.505", "background": "field", "licence": "to be verified (Zenodo)",
     "url": "https://zenodo.org/records/5557313",
     "note": "University of Cagliari. Classes slug/spot/curl/healthy: no scab, but healthy pear leaves and fruits "
             "and other diseases useful as negatives; 'curl' is NOT peach leaf curl."},
    {"name": "PlantVillage", "diseases": "scab", "hosts": "apple", "organs": "leaf",
     "images": "~630 'Apple_scab'", "background": "lab", "licence": "to be verified",
     "url": "https://github.com/spMohanty/PlantVillage-Dataset",
     "note": "Not recommended: only detached leaves on uniform background, would worsen the field/laboratory imbalance."},
]

# Keywords searched for in the names of folders, files and columns of the accompanying CSVs of the downloaded data sets.
PATHOLOGY_KEYWORDS = {
    "scab": ["scab", "venturia", "ticchiolatura", "inaequalis", "pirina", "pyrina"],
    "brown_rot": ["brown_rot", "brownrot", "monilia", "monilinia", "moniliosi", "blossom_blight"],
    "leaf_curl": ["leaf_curl", "leafcurl", "curl", "taphrina", "bolla"],
    "sharka": ["sharka", "plum_pox", "pox", "ppv"],
    "psa": ["psa", "actinidiae", "bacterial_canker"],
    "brown_spot": ["stemphylium", "brown_spot", "maculatura"],
    "healthy": ["healthy", "sano", "sana", "sani"],
}
OTHER_DISEASE_KEYWORDS = ["rust", "frog_eye", "frogeye", "powdery", "mildew", "complex", "black_rot", "bacterial_spot",
                          "shot_hole", "cedar", "spot", "slug", "canker", "scorch", "blight"]
HOST_KEYWORDS = {
    "apple": ["apple", "malus", "melo", "mela", "mele"],
    "pear": ["pear", "pyrus", "pero", "pera", "pere"],
    "peach": ["peach", "persica", "pesco", "pesca", "pesche", "nectarine", "nettarina"],
    "plum": ["plum", "susino", "prugna", "prugne", "domestica"],
    "apricot": ["apricot", "albicocco", "albicocca", "armeniaca"],
    "cherry": ["cherry", "ciliegio", "ciliegia", "avium"],
    "kiwi": ["kiwi", "actinidia"],
}
ORGAN_KEYWORDS = {
    "leaf": ["leaf", "leaves", "foglia", "foglie"],
    "fruit": ["fruit", "fruits", "frutto", "frutti"],
    "flower": ["flower", "flowers", "blossom", "fiore", "fiori"],
    "shoot": ["shoot", "twig", "germoglio", "rametto"],
}

INAT_TAXA = {
    "leaf_curl": ["Taphrina deformans"],
    "brown_rot": ["Monilinia fructicola", "Monilinia laxa", "Monilinia fructigena"],
    "scab": ["Venturia inaequalis", "Venturia pyrina"],
    "sharka": ["Potyvirus plumpoxi"],                 # current iNaturalist name of "Plum pox virus"
    "psa": ["Pseudomonas syringae actinidiae"],
    "brown_spot": ["Stemphylium vesicarium"],   # includes Pleospora allii; almost all photos are on other plants
}
# iNaturalist taxon_id: for renamed taxa or pathovars the search uses the id instead of the name
INAT_TAXON_IDS = {"Potyvirus plumpoxi": 1554912, "Plum pox virus": 1554912,
                  "Pseudomonas syringae actinidiae": 1409062, "Stemphylium vesicarium": 1017690}
# Hosts for the healthy images (--inat-healthy): iNaturalist taxon_id and observations to take (one photo each).
# Apple has more because apple scab has many field photos and the healthy field photos are few.
INAT_HOSTS = {
    "apple": {"taxa": [469472], "n": 120},          # Malus domestica
    "pear": {"taxa": [63951], "n": 60},             # Pyrus communis
    "plum": {"taxa": [63735], "n": 60},             # Prunus domestica
    "apricot": {"taxa": [135331], "n": 60},         # Prunus armeniaca
    "cherry": {"taxa": [61964, 68763], "n": 60},    # Prunus avium, Prunus cerasus
    "kiwi": {"taxa": [55149], "n": 60},             # Actinidia chinensis (also var. deliciosa)
    "peach": {"taxa": [78755], "n": 60},            # Prunus persica (also nectarines)
}
# Months with leaves and fruits but no flowering, so the healthy images are not filled with flowers and bare trees.
INAT_HEALTHY_MONTHS = "6,7,8,9,10"
# iNaturalist annotation "Flowers and Fruits" (term_id 12) -> (term_value_id, organ to suggest to the review).
# Used to search for healthy images precisely on the organs where the disease occurs: flowers (brown_rot, PSA), fruits (brown_rot).
# "none" = "No Flowers or Fruits": in spring these are mostly young leaves and shoots.
INAT_PHENOLOGY_TERM = 12
INAT_PHENOLOGY = {"flowers": (13, "flower"), "fruits": (14, "fruit"), "none": (21, "")}
INAT_LICENSES = "cc0,cc-by,cc-by-nc"
# iNaturalist codes -> SPDX identifiers used in the manifests (iNaturalist applies the 4.0 licences)
INAT_SPDX = {"cc0": "CC0-1.0", "cc-by": "CC-BY-4.0", "cc-by-nc": "CC-BY-NC-4.0", "cc-by-sa": "CC-BY-SA-4.0",
             "cc-by-nd": "CC-BY-ND-4.0", "cc-by-nc-sa": "CC-BY-NC-SA-4.0", "cc-by-nc-nd": "CC-BY-NC-ND-4.0"}
USER_AGENT = "SOW-RES dataset audit"


# ---------------------------------------------------------------- perceptual hashes

_COS = [[math.cos((2 * x + 1) * u * math.pi / 64) for x in range(32)] for u in range(8)]


def _phash(px):
    """64-bit pHash from 32x32 greyscale pixels: 8x8 DCT of the low frequencies, threshold at the median."""
    tmp = [[sum(_COS[u][x] * px[y * 32 + x] for x in range(32)) for y in range(32)] for u in range(8)]
    coeffs = [sum(_COS[v][y] * tmp[u][y] for y in range(32)) for v in range(8) for u in range(8)]
    med = sorted(coeffs[1:])[31]
    return sum(1 << i for i, c in enumerate(coeffs) if c > med)


def _dhash(px):
    """64-bit dHash from 9x8 pixels: comparison of each pixel with its right neighbour."""
    return sum(1 << (y * 8 + x) for y in range(8) for x in range(8) if px[y * 9 + x] > px[y * 9 + x + 1])


def _mirror(px, w):
    return [px[y * w + (w - 1 - x)] for y in range(len(px) // w) for x in range(w)]


def image_hashes(path):
    """(phash, dhash, mirrored phash, mirrored dhash, width, height, share of white background,
    mean colours on a 4x4 grid), or None if unreadable."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            im.draft("RGB", (256, 256))
            rgb = im.convert("RGB")
            grid = rgb.resize((4, 4), Image.Resampling.BOX).tobytes()
            g = rgb.convert("L")
            p = list(g.resize((32, 32), Image.Resampling.LANCZOS).tobytes())
            d = list(g.resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    except Exception:
        return None
    white = sum(v > 235 for v in p) / len(p)
    return _phash(p), _dhash(d), _phash(_mirror(p, 32)), _dhash(_mirror(d, 9)), w, h, round(white, 3), grid


def hash_all(paths, cache_path, workers):
    """Hashes of all files, with an on-disk cache (key: path, size, modification time)."""
    cache = {}
    if os.path.exists(cache_path):
        for r in read_csv(cache_path):
            cache[(r["path"], r["size"], r["mtime"])] = r
    keys = {}
    for p in paths:
        try:
            st = os.stat(p)
            keys[p] = (p, str(st.st_size), str(int(st.st_mtime)))
        except OSError:
            keys[p] = None
    todo = [p for p in paths if keys[p] and (keys[p] not in cache or not cache[keys[p]].get("grid"))]
    if todo:
        print(f"Computing hashes of {len(todo)} images...", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for p, res in zip(todo, ex.map(image_hashes, todo)):
                row = dict(zip(["path", "size", "mtime"], keys[p]))
                if res:
                    row.update(zip(["phash", "dhash", "phash_m", "dhash_m", "width", "height", "white", "grid"],
                                   [f"{v:016x}" for v in res[:4]] + list(res[4:7]) + [res[7].hex()]))
                cache[keys[p]] = row
        write_csv(cache_path, list(cache.values()),
                  ["path", "size", "mtime", "phash", "dhash", "phash_m", "dhash_m", "width", "height", "white", "grid"])
    out = {}
    for p in paths:
        r = cache.get(keys[p]) if keys[p] else None
        if r and r.get("phash"):
            out[p] = (int(r["phash"], 16), int(r["dhash"], 16), int(r["phash_m"], 16), int(r["dhash_m"], 16),
                      int(r["width"]), int(r["height"]), float(r["white"]), bytes.fromhex(r["grid"]))
    return out


class BKTree:
    """BK-tree on the Hamming distance, to find nearby hashes without comparing all pairs."""

    def __init__(self):
        self.root = None

    def add(self, h, item):
        if self.root is None:
            self.root = [h, [item], {}]
            return
        node = self.root
        while True:
            d = (node[0] ^ h).bit_count()
            if d == 0:
                node[1].append(item)
                return
            if d not in node[2]:
                node[2][d] = [h, [item], {}]
                return
            node = node[2][d]

    def query(self, h, radius):
        out, stack = [], [self.root] if self.root else []
        while stack:
            node = stack.pop()
            d = (node[0] ^ h).bit_count()
            if d <= radius:
                out.extend((item, d) for item in node[1])
            stack.extend(c for k, c in node[2].items() if d - radius <= k <= d + radius)
        return out


def color_distance(ga, gb, mirrored):
    """Mean difference (0-255) between the mean colours of the two 4x4 grids."""
    if mirrored:
        gb = bytes(gb[(y * 4 + 3 - x) * 3 + c] for y in range(4) for x in range(4) for c in range(3))
    return sum(abs(a - b) for a, b in zip(ga, gb)) / len(ga)


def near(ha, hb, args):
    """Distances (pHash, dHash, mirrored) if the two images are near identical, otherwise None."""
    best = None
    for pb, db, mirrored in ((hb[0], hb[1], False), (hb[2], hb[3], True)):
        dp, dd = (ha[0] ^ pb).bit_count(), (ha[1] ^ db).bit_count()
        # same structure but different colours (e.g. green leaf and rotten fruit): not the same photo.
        # If the structure matches almost completely it is the same photo retouched, and colour does not matter.
        if (dp > 8 or dd > 8) and color_distance(ha[7], hb[7], mirrored) > args.color_max:
            continue
        if max(ha[6], hb[6]) >= args.white_bg:
            # subject isolated on a white background (stock photo): the silhouette dominates the hash, strict thresholds are needed
            ok = dp <= args.phash_flat and dd <= args.dhash_flat
        else:
            ok = (dp <= args.phash_max and dd <= args.dhash_max) or (dp <= args.phash_loose and dd <= args.dhash_strict)
        if ok and (best is None or dp + dd < best[0] + best[1]):
            best = (dp, dd, mirrored)
    return best


def find_pairs(keys, hashes, args, against=None):
    """Near-identical pairs within `keys` (against=None) or between `keys` and the tree `against`."""
    tree = against
    if tree is None:
        tree = BKTree()
        for k in keys:
            tree.add(hashes[k][0], k)
    pairs = {}
    for k in keys:
        ha = hashes[k]
        for q in (ha[0], ha[2]):
            for other, _ in tree.query(q, max(args.phash_max, args.phash_loose)):
                if other == k or (against is None and other < k):
                    continue
                res = near(ha, hashes[other], args)
                if res and ((k, other) not in pairs or sum(res[:2]) < sum(pairs[(k, other)][:2])):
                    pairs[(k, other)] = res
    return pairs


def union_find_groups(keys, pairs, links=()):
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in list(pairs) + list(links):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = collections.defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


# ---------------------------------------------------------------- duplicates in our data set

def label_of(rec):
    return rec["rev_pathology"] or rec["orig_class"]


def dedup_own(records, args):
    root = args.root
    full = {os.path.join(root, r["path"]): r for r in records}
    hashes = hash_all(list(full), os.path.join(args.out, "hash_cache.csv"), args.workers)
    keys = [k for k in full if k in hashes]
    pairs = find_pairs(keys, hashes, args)
    # In the new clients the photos of the same observation (same plant) go into the same group even if they differ.
    by_obs = collections.defaultdict(list)
    for k in keys:
        if full[k]["source"] not in ("peach", "plantseg") and full[k]["url"]:
            by_obs[full[k]["url"]].append(k)
    # a link shared by many images is the page of the data set (e.g. PlantDoc), not a single observation
    links = [(ks[0], k) for ks in by_obs.values() if len(ks) <= 20 for k in ks[1:]]
    groups = union_find_groups(keys, pairs, links)

    rows, summary = [], []
    for i, members in enumerate(groups, 1):
        gid = f"G{i:04d}"
        recs = [full[m] for m in members]
        datasets = sorted({r["dataset"] for r in recs})
        splits = sorted({r["split"] for r in recs if r["split"]})
        labels = sorted({label_of(r) for r in recs})
        issues = []
        if len(splits) > 1:
            issues.append("different splits (train/test leakage)")
        if len(datasets) > 1:
            issues.append("different data sets")
        if len(labels) > 1:
            issues.append("different labels")
        for r in recs:
            r["dup_group"] = gid
            r["dup_size"] = len(members)
        if len(members) > 1:
            summary.append({"group": gid, "size": len(members), "datasets": ";".join(datasets),
                            "splits": ";".join(splits), "labels": ";".join(labels), "issues": "; ".join(issues),
                            "members": ";".join(r["path"] for r in recs)})
    for (a, b), (dp, dd, mirrored) in sorted(pairs.items()):
        ra, rb = full[a], full[b]
        rows.append({"path_a": ra["path"], "path_b": rb["path"], "phash_dist": dp, "dhash_dist": dd,
                     "mirrored": "yes" if mirrored else "no", "group": ra["dup_group"],
                     "label_a": label_of(ra), "label_b": label_of(rb), "split_a": ra["split"], "split_b": rb["split"]})
    for r in records:
        r.setdefault("dup_group", "")
        r.setdefault("dup_size", "")

    # Independent images per disease = distinct groups that contain that disease.
    independent = []
    for pat in list(TARGETS) + ["healthy"]:
        recs = [r for r in records if label_of(r) == pat]
        if not recs and pat != "healthy":
            continue
        grp = {r["dup_group"] for r in recs if r["dup_group"]}
        independent.append({"pathology": pat, "images": len(recs), "independent": len(grp),
                            "duplicates_removed": len(recs) - len(grp)})
    return {"hashes": hashes, "full": full, "pairs": rows, "groups": summary, "independent": independent,
            "tree_keys": keys}


def write_sheets(groups, root, out_dir, max_groups):
    """One contact sheet per group (up to 12 images), to check by eye that they really are duplicates."""
    os.makedirs(out_dir, exist_ok=True)
    thumb = 220
    for g in groups[:max_groups]:
        paths = g["members"].split(";")[:12]
        cols = min(4, len(paths))
        rows_n = math.ceil(len(paths) / cols)
        sheet = Image.new("RGB", (cols * thumb, rows_n * (thumb + 30) + 24), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 4), f"{g['group']}  n={g['size']}  {g['issues']}", fill="black")
        for i, p in enumerate(paths):
            x, y = (i % cols) * thumb, 24 + (i // cols) * (thumb + 30)
            try:
                with Image.open(os.path.join(root, p)) as im:
                    im.draft("RGB", (thumb * 2, thumb * 2))
                    im = im.convert("RGB")
                    im.thumbnail((thumb - 6, thumb - 6))
                    sheet.paste(im, (x + 3, y + 3))
            except Exception:
                pass
            draw.text((x + 3, y + thumb), os.path.basename(p)[:34], fill="black")
        sheet.save(os.path.join(out_dir, f"{g['group']}.jpg"), quality=85)


def manifest_names(root):
    """The two original manifests plus those of the added clients (<client>_manifest.csv)."""
    extra = sorted(fn for fn in os.listdir(root) if fn.endswith("_manifest.csv") and fn != "peach_manifest.csv")
    return ["peach_manifest.csv", "plantseg_Metadata_clean.csv"] + extra


def write_manifest_columns(root, records):
    """Adds duplicate_group and n_duplicates to the two manifests (after making a copy of them)."""
    by_path = {r["path"]: r for r in records}
    backup = os.path.join(root, f"backup_metadata_{datetime.date.today().isoformat()}")
    os.makedirs(backup, exist_ok=True)
    for name in manifest_names(root):
        path = os.path.join(root, name)
        if not os.path.exists(path):
            continue
        dst = os.path.join(backup, name.replace(".csv", ".before_dedup.csv"))
        if not os.path.exists(dst):
            shutil.copy2(path, dst)
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames)
            rows = list(reader)
        for col in ("duplicate_group", "n_duplicates"):
            if col not in fields:
                fields.append(col)
        for r in rows:
            rec = by_path.get(r["local_path"], {})
            r["duplicate_group"] = rec.get("dup_group", "")
            r["n_duplicates"] = rec.get("dup_size", 1) - 1 if rec.get("dup_size") else ""
        write_csv(path, rows, fields)
        print(f"Updated {name} (copy in {dst})", file=sys.stderr)


# ---------------------------------------------------------------- search in the downloaded data sets

def tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1_\2", text)
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def match_keywords(toks, table):
    joined = "_" + "_".join(toks) + "_"
    return [k for k, words in table.items() if any(f"_{w}_" in joined for w in words)]


def label_text(column, value):
    """Plain-text label of a cell: for one-hot columns (scab=1, rust=0) the name of the column counts."""
    value = str(value).strip()
    if value.lower() in ("1", "1.0", "true", "yes"):
        return str(column)
    if re.fullmatch(r"[-+]?[0-9.]+", value) or value.lower() in ("false", "no"):
        return ""
    return value


def sidecar_labels(directory):
    """Label text from the CSVs of the data set (key: file name without extension)."""
    labels = {}
    stems = {os.path.splitext(fn)[0] for _, _, files in os.walk(directory) for fn in files
             if os.path.splitext(fn)[1].lower() in IMAGE_EXT}
    for dirpath, _, files in os.walk(directory):
        for fn in files:
            if not fn.lower().endswith(".csv") or os.path.getsize(os.path.join(dirpath, fn)) > 100 << 20:
                continue
            try:
                rows = read_csv(os.path.join(dirpath, fn))
            except (UnicodeDecodeError, csv.Error):
                continue
            if not rows:
                continue
            for col in rows[0]:
                # the column with the file names, with or without extension (e.g. Plant Pathology 2020: "Train_0")
                vals = [os.path.splitext(os.path.basename(str(r.get(col) or "")))[0] for r in rows[:200]]
                if sum(v in stems for v in vals) > len(vals) / 2:
                    for r in rows:
                        name = os.path.splitext(os.path.basename(str(r.get(col) or "")))[0]
                        labels[name] = " ".join(label_text(c, v) for c, v in r.items() if c != col and v)
                    break
    return labels


def scan_dir(directory, args, own_tree, own_hashes, own_full):
    """Candidates from a downloaded folder: disease, host and organ inferred from paths and any CSVs."""
    directory = os.path.abspath(os.path.expanduser(directory))
    dataset = os.path.basename(directory.rstrip(os.sep))
    side = sidecar_labels(directory)
    found = []
    for dirpath, _, files in os.walk(directory):
        for fn in files:
            if os.path.splitext(fn)[1].lower() not in IMAGE_EXT:
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, directory)
            label = side.get(os.path.splitext(fn)[0], "")
            text = rel + " " + label
            toks = tokens(text)
            pats = [p for p in match_keywords(toks, PATHOLOGY_KEYWORDS) if p != "healthy"]
            if not pats and "healthy" not in match_keywords(toks, PATHOLOGY_KEYWORDS):
                if not args.default_label:
                    continue
                pats = [] if args.default_label == "healthy" else [args.default_label]
            found.append({"dataset": dataset, "source_root": directory, "path": path,
                          "license": args.license or "", "source_url": args.source_url or "",
                          "label_text": label[:120],
                          "pathology": ";".join(pats) or "healthy",
                          "other_disease": ";".join(w for w in OTHER_DISEASE_KEYWORDS
                                                    if f"_{w}_" in "_" + "_".join(toks) + "_"),
                          "host": ";".join(match_keywords(toks, HOST_KEYWORDS)) or (args.host or ""),
                          "organ": ";".join(match_keywords(toks, ORGAN_KEYWORDS))})
    return classify_candidates(found, args, own_tree, own_hashes, own_full)


def classify_candidates(found, args, own_tree, own_hashes, own_full):
    """Status of each candidate: already in our data set, duplicate of another candidate, non-target host, etc."""
    paths = [c["path"] for c in found if os.path.exists(c["path"])]
    hashes = hash_all(paths, os.path.join(args.out, "hash_cache_external.csv"), args.workers) if paths else {}
    allh = dict(own_hashes)
    allh.update(hashes)
    vs_own = find_pairs([p for p in paths if p in hashes], allh, args, against=own_tree)
    internal = find_pairs([p for p in paths if p in hashes], hashes, args)
    groups = union_find_groups([p for p in paths if p in hashes], internal)
    gid = {}
    for i, g in enumerate(groups, 1):
        for p in g:
            gid[p] = (f"E{i:05d}", len(g), g[0])
    for c in found:
        p = c["path"]
        h = hashes.get(p)
        c["width"], c["height"] = (h[4], h[5]) if h else ("", "")
        c["dup_group"], c["dup_size"], first = gid.get(p, ("", "", p))
        own = [(o, d) for (a, o), d in vs_own.items() if a == p]
        c["already_present"] = os.path.relpath(own[0][0], args.root) if own else ""
        pats = [x for x in c["pathology"].split(";") if x]
        hosts = [x for x in c["host"].split(";") if x]
        status = []
        if c.get("url") and not h:
            status.append("to_download")
        elif not h:
            status.append("unreadable")
        if own:
            status.append("already_present")
        if h and first != p:
            status.append("internal_duplicate")
        if h and min(h[4], h[5]) < args.min_side:
            status.append("too_small")
        if len(pats) > 1 or (c.get("other_disease") and pats != ["healthy"]):
            status.append("multi_label")
        target = [x for x in pats if x in TARGETS]
        if target and hosts and not any(hh in TARGETS[t]["hosts"] for t in target for hh in hosts):
            status.append("host_not_target")
        elif target and not hosts:
            status.append("host_to_verify")
        c["status"] = ";".join(status) or "candidate"
    return found


# ---------------------------------------------------------------- iNaturalist

def inat_get(params):
    url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except Exception as e:  # unstable network or rate limit: retry with increasing wait
            if attempt == 2:
                raise
            print(f"  iNaturalist error ({e}), retrying...", file=sys.stderr)
            time.sleep(5 * (attempt + 1))


def search_inat(args):
    """Openly licensed photos for the taxa of the target diseases. Downloads nothing without --download."""
    found = []
    for pat, taxa in INAT_TAXA.items():
        for taxon in taxa:
            if args.inat_taxa and taxon not in args.inat_taxa:
                continue
            params = {"photos": "true", "photo_license": args.inat_licenses, "per_page": 200,
                      "order_by": "id", "order": "asc", "id_above": 0}
            if taxon in INAT_TAXON_IDS:
                params["taxon_id"] = INAT_TAXON_IDS[taxon]
            else:
                params["taxon_name"] = taxon
            if not args.inat_all_grades:
                params["quality_grade"] = "research"
            if args.inat_place:
                params["place_id"] = args.inat_place
            n_obs = 0
            while n_obs < args.inat_max:
                data = inat_get(params)
                results = data.get("results", [])
                if not results:
                    break
                for obs in results:
                    if args.inat_observations and obs["id"] not in args.inat_observations:
                        continue
                    n_obs += 1
                    for ph in obs.get("photos", []):
                        lic = (ph.get("license_code") or "").lower()
                        if lic not in args.inat_licenses.split(","):
                            continue
                        found.append({
                            "dataset": "iNaturalist", "pathology": pat, "taxon": (obs.get("taxon") or {}).get("name", taxon),
                            "observation": obs.get("uri", ""), "photo_id": ph.get("id"),
                            "url": (ph.get("url") or "").replace("/square.", f"/{args.inat_size}."),
                            "license": INAT_SPDX.get(lic, lic.upper()), "attribution": ph.get("attribution", ""),
                            "observed_on": obs.get("observed_on") or "", "place": obs.get("place_guess") or "",
                            "quality": obs.get("quality_grade", ""), "host": "", "organ": "", "other_disease": "",
                            "path": ""})
                    if n_obs >= args.inat_max:
                        break
                params["id_above"] = results[-1]["id"]
                time.sleep(1)  # iNaturalist asks for at most ~1 request per second
            print(f"  iNaturalist {taxon}: {n_obs} observations", file=sys.stderr)
    return download_inat(found, args)


def search_inat_healthy(args):
    """One photo per observation of the hosts in INAT_HOSTS, from June to October, as 'healthy' candidates.

    iNaturalist does not say whether the plant is healthy: host, organ and absence of symptoms are decided in the visual review.
    Cultivated plants (orchards) have grade "casual", so all quality grades are taken here.
    If the chosen place_id does not have enough observations, it fills up with the rest of the world.
    With --inat-phenology it searches only observations annotated with flowers, fruits or neither, in all months
    (unless --inat-months). Skips the observations already in inaturalist_manifest.csv.
    """
    found, seen = [], set()
    manifest = os.path.join(args.root, "inaturalist_manifest.csv")
    if os.path.exists(manifest):
        seen = {int(r["source_url"].rstrip("/").rsplit("/", 1)[-1]) for r in read_csv(manifest)
                if r.get("source_url", "").rstrip("/").rsplit("/", 1)[-1].isdigit()}
    term_value, organ = INAT_PHENOLOGY[args.inat_phenology] if args.inat_phenology else (None, "")
    months = args.inat_months if args.inat_months is not None else ("" if term_value else INAT_HEALTHY_MONTHS)
    hosts = args.inat_healthy or list(INAT_HOSTS)
    for host in hosts:
        spec = INAT_HOSTS[host]
        want = args.inat_healthy_max or spec["n"]
        n_obs = 0
        for place in ([args.inat_place] if args.inat_place else []) + [None]:
            for taxon_id in spec["taxa"]:
                params = {"taxon_id": taxon_id, "photos": "true", "photo_license": args.inat_licenses,
                          "per_page": 200, "order_by": "id", "order": "asc", "id_above": 0}
                if months:
                    params["month"] = months
                if term_value:
                    params.update(term_id=INAT_PHENOLOGY_TERM, term_value_id=term_value)
                if place:
                    params["place_id"] = place
                while n_obs < want:
                    results = inat_get(params).get("results", [])
                    if not results:
                        break
                    for obs in results:
                        photos = [ph for ph in obs.get("photos", [])
                                  if (ph.get("license_code") or "").lower() in args.inat_licenses.split(",")]
                        if not photos or obs["id"] in seen:
                            continue
                        seen.add(obs["id"])
                        ph = photos[0]
                        n_obs += 1
                        found.append({
                            "dataset": "iNaturalist", "pathology": "healthy",
                            "taxon": (obs.get("taxon") or {}).get("name", ""),
                            "observation": obs.get("uri", ""), "photo_id": ph.get("id"),
                            "url": (ph.get("url") or "").replace("/square.", f"/{args.inat_size}."),
                            "license": INAT_SPDX.get((ph.get("license_code") or "").lower(), ""),
                            "attribution": ph.get("attribution", ""),
                            "observed_on": obs.get("observed_on") or "", "place": obs.get("place_guess") or "",
                            "quality": obs.get("quality_grade", ""), "host": host, "organ": organ, "other_disease": "",
                            "path": ""})
                        if n_obs >= want:
                            break
                    params["id_above"] = results[-1]["id"]
                    time.sleep(1)  # iNaturalist asks for at most ~1 request per second
            if n_obs >= want:
                break
        print(f"  iNaturalist healthy {host} ({args.inat_phenology or 'months ' + months}): {n_obs} observations",
              file=sys.stderr)
    return download_inat(found, args)


def download_inat(found, args):
    """With --download, downloads the photos to <out>/inat/<disease>/<observation>_<photo>.jpg."""
    if args.download:
        for c in found:
            dst = os.path.join(args.out, "inat", c["pathology"], f"{c['observation'].rsplit('/', 1)[-1]}_{c['photo_id']}.jpg")
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    req = urllib.request.Request(c["url"], headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as f:
                        f.write(resp.read())
                    time.sleep(0.5)
                except Exception as e:
                    print(f"  download failed {c['url']}: {e}", file=sys.stderr)
                    continue
            c["path"] = dst
    return found


# ---------------------------------------------------------------- Wikimedia Commons

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
# the Wikimedia policy asks for an identifiable User-Agent with a reference (project page)
COMMONS_UA = USER_AGENT  # Wikimedia asks for a contact in the user agent: add it before use
# Commons LicenseShortName -> SPDX. PD = public domain (author's dedication or work of the US government).
COMMONS_SPDX = {"CC0": "CC0-1.0", "CC BY 3.0": "CC-BY-3.0", "CC BY 3.0 us": "CC-BY-3.0-US", "CC BY 4.0": "CC-BY-4.0",
                "CC BY-SA 3.0": "CC-BY-SA-3.0", "CC BY-SA 4.0": "CC-BY-SA-4.0", "Public domain": "PD"}


def strip_html(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(text or ""))).strip()


def commons_get(url, raw=False):
    """GET to Wikimedia with the User-Agent required by their policy and waiting on 429 (Retry-After)."""
    req = urllib.request.Request(url, headers={"User-Agent": COMMONS_UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read() if raw else json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 3:
                raise
            wait = int(e.headers.get("Retry-After") or 15 * (attempt + 1))
            print(f"  Commons: 429, waiting {wait} s...", file=sys.stderr)
            time.sleep(wait)


def search_commons(args):
    """Wikimedia Commons files given with --commons disease:File:Name.jpg; licence and author from the API (extmetadata).

    With --download, downloads the original to <out>/commons/<disease>/. Host and organ stay empty: the visual
    review assigns them. Licences not in COMMONS_SPDX (e.g. GFDL alone, CC BY-ND) are skipped with a warning.
    """
    found = []
    for spec in args.commons:
        pathology, _, title = spec.partition(":")
        if pathology not in TARGETS and pathology != "healthy":
            raise ValueError(f"--commons: unknown disease '{pathology}' in '{spec}' (use disease:File:Name.jpg)")
        if not title.startswith("File:"):
            title = "File:" + title
        params = {"action": "query", "format": "json", "prop": "imageinfo", "titles": title,
                  "iiprop": "url|size|extmetadata",
                  "iiextmetadatafilter": "LicenseShortName|Artist|Credit|ImageDescription|DateTimeOriginal"}
        data = commons_get(COMMONS_API + "?" + urllib.parse.urlencode(params))
        for page in data.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [None])[0]
            if not info:
                print(f"  Commons: {title} not found", file=sys.stderr)
                continue
            em = info.get("extmetadata", {})
            lic = em.get("LicenseShortName", {}).get("value", "")
            spdx = COMMONS_SPDX.get(lic)
            if not spdx:
                print(f"  Commons: licence '{lic}' not in COMMONS_SPDX, skipping {title}", file=sys.stderr)
                continue
            artist = strip_html(em.get("Artist", {}).get("value", "")) or strip_html(em.get("Credit", {}).get("value", ""))
            found.append({
                "dataset": "Wikimedia Commons", "pathology": pathology, "taxon": "",
                "observation": info.get("descriptionurl", ""), "photo_id": page.get("pageid"),
                # the API adds utm parameters to the file URL: they are removed (clean file name and provenance)
                "url": urllib.parse.urlunparse(urllib.parse.urlparse(info.get("url", ""))._replace(query="")),
                "license": spdx,
                "attribution": (f"{artist}, " if artist else "") + f"Wikimedia Commons ({lic})",
                "observed_on": (em.get("DateTimeOriginal", {}).get("value") or "")[:10], "place": "", "quality": "",
                "label_text": strip_html(em.get("ImageDescription", {}).get("value", ""))[:120],
                "host": "", "organ": "", "other_disease": "", "path": ""})
        time.sleep(0.5)
    if args.download:
        for c in found:
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", urllib.parse.unquote(c["url"].rsplit("/", 1)[-1]))
            dst = os.path.join(args.out, "commons", c["pathology"], name)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    with open(dst, "wb") as f:
                        f.write(commons_get(c["url"], raw=True))
                    time.sleep(1)
                except Exception as e:
                    print(f"  download failed {c['url']}: {e}", file=sys.stderr)
                    continue
            c["path"] = dst
    return found


# ---------------------------------------------------------------- Bugwood (ipmimages.org)

BUGWOOD_API = "https://api.bugwoodcloud.org/v2/"
# Bugwood subjects -> disease: --bugwood 9385 9483 12162 (sharka, M. fructicola, M. laxa)
BUGWOOD_SUBJECTS = {9385: "sharka", 9483: "monilia", 12162: "monilia"}
BUGWOOD_ORGANS = {"Flower(s)": "flower", "Fruit(s)": "fruit", "Foliage": "leaf"}
# "commercial" field of the API, interpreted by comparing it with the licence shown on the website
BUGWOOD_LICENSES = {1: "CC-BY-NC-3.0", 2: "CC-BY-3.0-US"}
# useful descriptors: symptoms on the plant; spores, cultures, vectors, research photos excluded
BUGWOOD_DESCRIPTORS = {"Symptoms", "Sign", "Flower(s)", "Fruit(s)", "Foliage", "Plant(s)", "Damage"}
BUGWOOD_HOSTS = {"peach": "peach", "nectarine": "peach", "apricot": "apricot", "plum": "plum", "cherry plum": "plum",
                 "european plum": "plum", "japanese plum": "plum", "sweet cherry": "cherry", "sour cherry": "cherry",
                 "cherry": "cherry", "plum/cherry": "plum", "apple": "apple", "pear": "pear", "almond": "almond",
                 "kiwi": "kiwi"}


def bugwood_get(path):
    req = urllib.request.Request(BUGWOOD_API + path, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except Exception as e:
            if attempt == 2:
                raise
            print(f"  Bugwood error ({e}), retrying...", file=sys.stderr)
            time.sleep(5 * (attempt + 1))


def search_bugwood(args):
    """Symptom photos of the given Bugwood subjects, with licence and host read from the API; downloads with --download.

    The accepted licences are those of --bugwood-licenses; CC BY-NC photos go into training only
    (column training_only, set at import).
    """
    found = []
    allowed = {x.strip().upper() for x in args.bugwood_licenses.split(",")}
    for sid in args.bugwood:
        pathology = BUGWOOD_SUBJECTS.get(sid)
        if not pathology:
            raise ValueError(f"Bugwood subject {sid} not in BUGWOOD_SUBJECTS: add it with its disease")
        rows, page = [], 1
        while True:
            d = bugwood_get(f"image?page={page}&pagesize=100&subject={sid}")
            rows += d["data"]
            if not d["data"] or len(rows) >= d["totalrows"]:
                break
            page += 1
            time.sleep(1)
        kept = 0
        for r in rows:
            if r.get("descriptorname") not in BUGWOOD_DESCRIPTORS:
                continue
            detail = bugwood_get(f"image/{r['imagenumber']}")
            time.sleep(1)
            lic = BUGWOOD_LICENSES.get(detail.get("commercial"))
            if not lic or lic.upper() not in allowed:
                continue
            hostname = (r.get("hostname") or "").strip().lower()
            kept += 1
            found.append({
                "dataset": "Bugwood", "pathology": pathology, "taxon": r.get("scientificname", ""),
                "observation": f"https://www.ipmimages.org/browse/image/{r['imagenumber']}",
                "photo_id": r["imagenumber"], "license": lic, "attribution": (r.get("citation") or "").strip(),
                "url": f"https://bugwoodcloud.org/images/1536x1024/{r['imagenumber']}.jpg",
                "observed_on": (detail.get("datetaken") or detail.get("dateacquired") or "")[:10],
                "place": "", "quality": detail.get("imagetype") or "",
                "host": BUGWOOD_HOSTS.get(hostname, hostname.replace(" ", "_")),
                "organ": BUGWOOD_ORGANS.get(r.get("descriptorname"), ""), "other_disease": "",
                "label_text": re.sub(r"<[^>]+>", "", r.get("description") or "")[:120], "path": ""})
        print(f"  Bugwood {sid} ({pathology}): {len(rows)} images, {kept} useful", file=sys.stderr)
    if args.download:
        for c in found:
            dst = os.path.join(args.out, "bugwood", c["pathology"], f"bugwood_{c['photo_id']}.jpg")
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    for url in (c["url"], c["url"].replace("1536x1024", "768x512")):
                        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                        try:
                            with urllib.request.urlopen(req, timeout=60) as resp:
                                data = resp.read()
                            break
                        except urllib.error.HTTPError:
                            continue
                    else:
                        raise OSError("no size available")
                    with open(dst, "wb") as f:
                        f.write(data)
                    time.sleep(0.5)
                except Exception as e:
                    print(f"  download failed {c['url']}: {e}", file=sys.stderr)
                    continue
            c["path"] = dst
    return found


# ---------------------------------------------------------------- import as new clients

# Statuses that exclude a candidate from the import.
BLOCKING = {"already_present", "internal_duplicate", "too_small", "unreadable", "to_download",
            "host_not_target", "multi_label"}
REVIEW_FIELDS = ["reviewed_disease", "causal_agent", "host", "organ", "background", "review_confidence",
                 "review_notes", "modified_in_review", "modified_fields", "review"]
CLIENT_FIELDS = (["client", "dataset", "source_label", "source_host", "source_organ", "source_status", "local_path",
                  "sha256", "width", "height", "license", "attribution", "source_url", "original_path", "taxon",
                  "observed_on", "country", "split", "training_only"] + REVIEW_FIELDS + ["duplicate_group", "n_duplicates"])
# Non-commercial or no-derivatives licences: training only (never in the published test)
ONLY_TRAINING = re.compile(r"(^|-)(NC|ND)(-|$)", re.I)
PROTECTED = {"peach", "plantseg", "audit", "scripts"}


def client_name(dataset):
    return re.sub(r"[^a-z0-9]+", "_", dataset.lower()).strip("_")


def import_candidates(candidates, args):
    """Copies the usable candidates to <root>/<client>/<disease>/ and adds them to <client>_manifest.csv.

    Every external source is a separate client (for federated training). The new rows have only
    the label of the source: the review columns stay empty until the images are reviewed.
    """
    by_client = collections.defaultdict(list)
    skipped = collections.Counter()
    for c in candidates:
        flags = set(c["status"].split(";")) & BLOCKING
        if flags:
            skipped.update(flags)
        else:
            by_client[client_name(c["dataset"])].append(c)
    imported = collections.Counter()
    for client, cands in by_client.items():
        if client in PROTECTED:
            raise ValueError(f"The client '{client}' matches an existing folder: rename the source folder")
        manifest = os.path.join(args.root, f"{client}_manifest.csv")
        rows = read_csv(manifest) if os.path.exists(manifest) else []
        known = {r["sha256"] for r in rows}
        per_class = collections.Counter(r["source_label"] for r in rows)
        # random but reproducible order, so the limit does not take only the first folders of the data set
        cands = sorted(cands, key=lambda c: c["path"] or c.get("url", ""))
        random.Random(args.seed).shuffle(cands)
        for c in cands:
            pathology = c["pathology"].split(";")[0] or "healthy"
            if args.max_per_class and per_class[pathology] >= args.max_per_class:
                skipped["over_max_per_class"] += 1
                continue
            sha = sha256_of(c["path"])
            if sha in known:
                continue
            if c.get("source_root"):
                name = os.path.relpath(c["path"], c["source_root"]).replace(os.sep, "__")
            else:
                name = os.path.basename(c["path"])
            rel = os.path.join(client, pathology, name)
            dst = os.path.join(args.root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(c["path"], dst)
            rows.append({
                "client": client, "dataset": c["dataset"], "source_label": pathology,
                "source_host": c.get("host", "").split(";")[0], "source_organ": c.get("organ", ""),
                "source_status": c["status"], "local_path": rel, "sha256": sha,
                "width": c["width"], "height": c["height"], "license": c.get("license", ""),
                "attribution": c.get("attribution", ""), "source_url": c.get("observation") or c.get("source_url", ""),
                "original_path": c.get("url") or os.path.relpath(c["path"], c.get("source_root") or args.root),
                "taxon": c.get("taxon", ""), "observed_on": c.get("observed_on", ""),
                # only the country: the rest of place_guess can reveal the exact location of the observer
                "country": (c.get("place") or "").rsplit(",", 1)[-1].strip(),
                "split": "", "training_only": "yes" if ONLY_TRAINING.search(c.get("license", "")) else "",
                **{f: "" for f in REVIEW_FIELDS}, "duplicate_group": "", "n_duplicates": "",
            })
            known.add(sha)
            per_class[pathology] += 1
            imported[(client, pathology)] += 1
        # keep the columns added after the import (split_saw, overlays...)
        extra = [k for r in rows for k in r if k not in CLIENT_FIELDS]
        write_csv(manifest, rows, CLIENT_FIELDS + list(dict.fromkeys(extra)))
    for (client, pathology), n in sorted(imported.items()):
        print(f"Imported {n} images into {client}/{pathology}", file=sys.stderr)
    if skipped:
        print("Excluded: " + ", ".join(f"{k} {v}" for k, v in skipped.most_common()), file=sys.stderr)
    return imported, skipped


# ---------------------------------------------------------------- report

def write_report(path, args, records, own, candidates):
    groups = own["groups"]
    in_groups = sum(g["size"] for g in groups)
    leaks = [g for g in groups if "split" in g["issues"]]
    conflicts = [g for g in groups if "labels" in g["issues"]]
    cross = [g for g in groups if "different data sets" in g["issues"]]
    L = [f"# Duplicates and new sources — {datetime.date.today().isoformat()}", "",
         f"Thresholds: (pHash <= {args.phash_max} and dHash <= {args.dhash_max}) or (pHash <= {args.phash_loose} and "
         f"dHash <= {args.dhash_strict}), bits out of 64, also on the mirrored image. Burst shots with a "
         "shifted framing can be missed: for those the per-session split applies.", "",
         "## Near duplicates in the current data set", "",
         f"- Images analysed: {len(own['tree_keys'])} of {len(records)}",
         f"- Groups with more than one image: {len(groups)} ({in_groups} images)",
         f"- Groups that cross the PlantSeg splits (train/test leakage): {len(leaks)}",
         f"- Groups with different labels: {len(conflicts)}",
         f"- Groups with images from different data sets: {len(cross)}", "",
         "| Disease | Images | Independent | Duplicates |", "|---|---:|---:|---:|"]
    for r in own["independent"]:
        L.append(f"| {r['pathology']} | {r['images']} | {r['independent']} | {r['duplicates_removed']} |")
    L += ["", "The train/val/test split must be made by `duplicate_group` (and by session), never by single image.", ""]
    for title, sel in (("Train/test leakage", leaks), ("Different labels in the same group", conflicts)):
        if sel:
            L += [f"### {title}", ""]
            L += [f"- {g['group']} ({g['size']}): {g['labels']} — {g['splits']} — {g['members'][:200]}" for g in sel[:30]]
            L.append("")
    L += ["## Public sources found", "", "| Source | Diseases | Hosts | Organs | Images | Licence |",
          "|---|---|---|---|---|---|"]
    L += [f"| [{f['name']}]({f['url']}) | {f['diseases']} | {f['hosts']} | {f['organs']} | {f['images']} | {f['licence']} |"
          for f in SOURCES]
    L += ["", "For sharka and pear scab there are no usable public data sets: field collection is needed.", ""]
    if candidates:
        L += ["## Candidates from the external sources", "", "| Source | Disease | Status | Images |", "|---|---|---|---:|"]
        cnt = collections.Counter((c["dataset"], c["pathology"], c["status"]) for c in candidates)
        L += [f"| {d} | {p} | {s} | {n} |" for (d, p, s), n in sorted(cnt.items())]
        usable = collections.Counter(c["pathology"] for c in candidates if c["status"] == "candidate")
        L += ["", "Clean candidates (not already present, not duplicates, host and size ok) per disease: "
              + ", ".join(f"{p} {n}" for p, n in sorted(usable.items())), "",
              "Before adding them to the manifests they must be reviewed by eye like the other images."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    if argv is None and in_interactive():
        argv = []
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=default_root(), help="repository root")
    ap.add_argument("--out", help="output folder (default <root>/audit/duplicates)")
    # Thresholds calibrated by eye on the borderline pairs: below both they are always the same photo
    # or a burst shot; beyond them different photos of the same subject appear.
    ap.add_argument("--phash-max", type=int, default=14, help="maximum pHash distance (with --dhash-max)")
    ap.add_argument("--dhash-max", type=int, default=17, help="maximum dHash distance (with --phash-max)")
    ap.add_argument("--phash-loose", type=int, default=18, help="pHash accepted up to this value if dHash <= --dhash-strict")
    ap.add_argument("--dhash-strict", type=int, default=12)
    # Calibrated on PlantDoc: with leaves isolated on white the normal thresholds join different photos.
    ap.add_argument("--white-bg", type=float, default=0.35, help="share of white pixels above which the strict thresholds are used")
    ap.add_argument("--color-max", type=float, default=22, help="maximum difference of mean colour (0-255)")
    ap.add_argument("--phash-flat", type=int, default=10)
    ap.add_argument("--dhash-flat", type=int, default=12)
    ap.add_argument("--min-side", type=int, default=224, help="minimum side accepted for the candidates")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sheets", action="store_true", help="JPEG contact sheets of the groups in <out>/sheets")
    ap.add_argument("--max-sheets", type=int, default=200)
    ap.add_argument("--write-manifests", action="store_true",
                    help="add duplicate_group and n_duplicates to the two manifests (with a backup copy)")
    ap.add_argument("--scan", nargs="+", default=[], metavar="DIR", help="folders of downloaded data sets to scan")
    ap.add_argument("--inat", action="store_true", help="search for openly licensed photos on iNaturalist")
    ap.add_argument("--inat-place", type=int, help="iNaturalist place_id (6973 Italy, 97391 Europe)")
    ap.add_argument("--inat-max", type=int, default=500, help="maximum observations per taxon")
    ap.add_argument("--inat-all-grades", action="store_true", help="include unconfirmed observations")
    ap.add_argument("--inat-licenses", default=INAT_LICENSES,
                    help="accepted licences, comma-separated (cc0,cc-by for a repository without the NC restriction)")
    ap.add_argument("--inat-healthy", nargs="*", choices=list(INAT_HOSTS), metavar="HOST",
                    help="search for healthy plants of the given hosts (without names: all, " + ", ".join(INAT_HOSTS) + ")")
    ap.add_argument("--inat-healthy-max", type=int, help="observations per host (default: those of INAT_HOSTS)")
    ap.add_argument("--inat-phenology", choices=list(INAT_PHENOLOGY),
                    help="with --inat-healthy: only observations annotated with flowers, fruits or neither (none)")
    ap.add_argument("--inat-months", help="with --inat-healthy: months to search, e.g. 3,4,5 (\"\" = all; "
                                          "default " + INAT_HEALTHY_MONTHS + ", all with --inat-phenology)")
    ap.add_argument("--inat-taxa", nargs="+", metavar="TAXON",
                    help="with --inat, search only these taxa of INAT_TAXA (e.g. \"Monilinia laxa\" \"Potyvirus plumpoxi\")")
    ap.add_argument("--inat-observations", nargs="+", type=int, metavar="ID",
                    help="with --inat, keep only these observations (iNaturalist id), e.g. for a taxon with many hosts")
    ap.add_argument("--commons", nargs="+", metavar="DISEASE:FILE",
                    help="Wikimedia Commons files to import, e.g. sharka:File:Szarka_a1.jpg (licence and author from the API)")
    ap.add_argument("--bugwood", nargs="+", type=int, metavar="SUBJECT",
                    help="Bugwood subjects to search (e.g. 9385 sharka, 9483 M. fructicola, 12162 M. laxa)")
    ap.add_argument("--bugwood-licenses", default="CC-BY-3.0-US,CC-BY-NC-3.0",
                    help="accepted Bugwood licences (NC ones go into training only)")
    ap.add_argument("--inat-size", default="medium", choices=["small", "medium", "large", "original"])
    ap.add_argument("--download", action="store_true", help="download the iNaturalist photos to <out>/inat")
    ap.add_argument("--import", dest="do_import", action="store_true",
                    help="copy the non-duplicate candidates to <root>/<client>/ and update <client>_manifest.csv")
    ap.add_argument("--host", help="host to assign to the --scan images that do not state it (e.g. apple)")
    ap.add_argument("--default-label", help="label for the --scan images without keywords (e.g. healthy)")
    ap.add_argument("--license", help="licence of the data set scanned with --scan (e.g. CC-BY-4.0)")
    ap.add_argument("--source-url", help="page of the data set scanned with --scan, saved in the manifest")
    ap.add_argument("--max-per-class", type=int, default=400,
                    help="maximum images per disease in each client, counting those already imported (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random choice of the images beyond the limit")
    args = ap.parse_args(argv)
    if Image is None:
        sys.exit("Pillow is required: pip install pillow")
    args.out = args.out or os.path.join(args.root, "audit", "duplicates")
    os.makedirs(args.out, exist_ok=True)

    records = load_records(args.root)
    own = dedup_own(records, args)
    own_tree = BKTree()
    for k in own["tree_keys"]:
        own_tree.add(own["hashes"][k][0], k)
    candidates = []
    for d in args.scan:
        print(f"Scanning {d}...", file=sys.stderr)
        candidates += scan_dir(d, args, own_tree, own["hashes"], own["full"])
    if args.inat:
        print("Searching iNaturalist...", file=sys.stderr)
        candidates += classify_candidates(search_inat(args), args, own_tree, own["hashes"], own["full"])
    if args.commons:
        print("Downloading from Wikimedia Commons...", file=sys.stderr)
        candidates += classify_candidates(search_commons(args), args, own_tree, own["hashes"], own["full"])
    if args.bugwood:
        print("Searching Bugwood...", file=sys.stderr)
        candidates += classify_candidates(search_bugwood(args), args, own_tree, own["hashes"], own["full"])
    if args.inat_healthy is not None:
        print("Searching iNaturalist for healthy plants...", file=sys.stderr)
        candidates += classify_candidates(search_inat_healthy(args), args, own_tree, own["hashes"], own["full"])
    if candidates:
        write_csv(os.path.join(args.out, "candidates.csv"), candidates,
                  ["dataset", "pathology", "status", "host", "organ", "other_disease", "width", "height",
                   "already_present", "dup_group", "dup_size", "label_text", "path", "taxon", "observation", "url",
                   "license", "attribution", "observed_on", "place", "quality"])
    if args.do_import and candidates:
        imported, _ = import_candidates(candidates, args)
        if imported:
            # the duplicate groups must be recomputed including the new clients
            records = load_records(args.root)
            own = dedup_own(records, args)

    write_csv(os.path.join(args.out, "groups.csv"), own["groups"],
              ["group", "size", "datasets", "splits", "labels", "issues", "members"])
    write_csv(os.path.join(args.out, "pairs.csv"), own["pairs"],
              ["path_a", "path_b", "phash_dist", "dhash_dist", "mirrored", "group", "label_a", "label_b",
               "split_a", "split_b"])
    write_csv(os.path.join(args.out, "images.csv"), records,
              ["dataset", "path", "orig_class", "rev_pathology", "split", "dup_group", "dup_size"])
    write_csv(os.path.join(args.out, "independent.csv"), own["independent"],
              ["pathology", "images", "independent", "duplicates_removed"])
    write_csv(os.path.join(args.out, "sources.csv"), SOURCES, list(SOURCES[0].keys()))
    if args.sheets:
        write_sheets(own["groups"], args.root, os.path.join(args.out, "sheets"), args.max_sheets)
    if args.write_manifests or (args.do_import and candidates):
        write_manifest_columns(args.root, records)
    write_report(os.path.join(args.out, "report.md"), args, records, own, candidates)

    for r in own["independent"]:
        print(f"{r['pathology']:<17} {r['images']:>5} images  {r['independent']:>5} independent", file=sys.stderr)
    print(f"Duplicate groups: {len(own['groups'])}; external candidates: {len(candidates)}", file=sys.stderr)
    print(f"Report: {os.path.abspath(os.path.join(args.out, 'report.md'))}", file=sys.stderr)
    return {"records": records, "groups": own["groups"], "pairs": own["pairs"], "independent": own["independent"],
            "candidates": candidates, "sources": SOURCES}


# %%
if __name__ == "__main__":
    res = main()
#res = main(["--sheets"])                                   # run again with options
#res = main(["--scan", "/path/plant-pathology-2021"])      # search a downloaded data set
#res["groups"], res["independent"], res["candidates"]       # results to explore
