#!/usr/bin/env python3
"""Single train/val/test split for all clients and reorganisation of the folders of the new clients.

1. Folders: in the clients added with dedup_and_search.py --import (not in peach/ and plantseg/, which are never
   touched) every image is moved to the folder of its reviewed label (reviewed_disease):
   <client>/<disease>/ for the 6 target diseases and healthy, <client>/_excluded/<label>/ for everything else
   (to_verify, unusable, brown_rot_pome, other_disease...). This way whoever loads a client by
   folder does not train the model with the wrong labels of the source. local_path is updated in the
   manifest and in the files of audit/duplicates/.

2. Split: adds the columns split_saw (train, val, test, excluded) and split_reason to every manifest.
   - excluded: reviewed label other than the 6 diseases and healthy, or image not yet reviewed, or column
     overlays = watermark (copyrighted photos, e.g. stock agencies: the watermark must not be removed) or
     marks (arrows or circles drawn on the symptoms, which the model would learn to look for).
   - exclusion (optional column, free text): if not empty the image is excluded with that reason, while
     staying in the manifest and in the folder of its label (e.g. healthy apple and pear of NZDL,
     which the model used as a domain shortcut; low-quality copies of photos present in other clients).
   - overlays = text (titles, captions, logos) or boxes (several photos side by side): train and val only.
   - training_only = si (NC or ND licences): train and val only, never in the test.
   - Groups (column split_group): the images of the same duplicate_group (near duplicates, photos of the same
     iNaturalist observation) always end up in the same split, and so do burst shots, i.e. consecutive photos
     from the same camera, with the same label, at most --burst-seconds seconds apart (from EXIF).
   - The split is made per client, label and host (every federated client has its own train/val/test).
   - The test contains only field groups (background = field), with shorter side >= --min-side and review
     confidence not low; laboratory, composite and small images go to train or val.
   The original Split column of PlantSeg is not modified: split_saw replaces it because the original
   puts near duplicates in both train and test.

3. Stable split: images that already have a split_saw keep it; only new ones (or those usable again,
   e.g. confirmed to_verify) are assigned, filling the quotas of each stratum. If a group
   joins images with different splits, the majority split wins (on a tie test, then val); test is kept only
   if the whole group is eligible. Images that leave the test are reported.
   --reset recomputes everything from scratch. --snapshot v1 saves the list (SHA-256) of the test in
   audit/test_v1.csv; at every run the script checks that the images of the snapshots are still in the test.

Command-line use (from the repository root):
    python3 scripts/make_splits.py                     # assign only the new images
    python3 scripts/make_splits.py --snapshot v1       # freeze the current list of the test
    python3 scripts/make_splits.py --reset             # recompute everything (changes the test: only before using it)

Interactive use:
    res = main()
    res = main(["--no-move"])

Before modifying the manifests it copies them to backup_metadata_<date>/<manifest>.before_split.csv
(only if the copy does not exist yet).
"""

import argparse
import collections
import csv
import datetime
import os
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

try:
    from PIL import Image
except ImportError:
    Image = None

_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
for _p in (_here, os.path.join(_here, "scripts")):
    if os.path.exists(os.path.join(_p, "check_dataset.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
from check_dataset import TARGETS, default_root, in_interactive, read_csv, write_csv  # noqa: E402

USABLE = set(TARGETS) | {"healthy"}
OVERLAYS_EXCLUDED = {"watermark": "watermark / copyright", "marks": "drawn arrows or circles"}
PROTECTED = {"peach", "plantseg"}
SPLITS = ("train", "val", "test")
# names as they enter the seed of the shuffle: the split in the manifests was drawn with these spellings
SEED_NAMES = {"brown_rot": "monilia", "leaf_curl": "bolla", "scab": "ticchiolatura", "brown_spot": "maculatura_bruna",
              "other_disease": "altra_malattia", "to_verify": "da_verificare", "insect_damage": "danno_insetti",
              "brown_rot_pome": "monilia_pomacee", "unusable": "non_utilizzabile",
              "peach_scab": "ticchiolatura_pesco", "theses_oa": "tesi_oa"}
AUDIT_FILES = ["hash_cache.csv", "images.csv", "groups.csv", "pairs.csv", "candidates.csv"]


def manifests(root):
    """(client, file) for the two original manifests and for every <client>_manifest.csv."""
    out = [("peach", "peach_manifest.csv"), ("plantseg", "plantseg_Metadata_clean.csv")]
    out += [(fn[: -len("_manifest.csv")], fn) for fn in sorted(os.listdir(root))
            if fn.endswith("_manifest.csv") and fn != "peach_manifest.csv"]
    return [(c, fn) for c, fn in out if os.path.exists(os.path.join(root, fn))]


def load(root):
    data = {}
    for client, fn in manifests(root):
        path = os.path.join(root, fn)
        with open(path, newline="", encoding="utf-8") as f:
            fields = next(csv.reader(f))
        data[client] = {"file": fn, "fields": fields, "rows": read_csv(path)}
    return data


def backup(root, data):
    folder = os.path.join(root, f"backup_metadata_{datetime.date.today().isoformat()}")
    os.makedirs(folder, exist_ok=True)
    for d in data.values():
        dst = os.path.join(folder, d["file"].replace(".csv", ".before_split.csv"))
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(root, d["file"]), dst)
    return folder


# ---------------------------------------------------------------- 1. folders of the new clients

def target_dir(client, label):
    return f"{client}/{label}" if label in USABLE else f"{client}/_excluded/{label}"


def move_files(root, data):
    """Moves the images of the new clients to the folder of the reviewed label. Returns {old: new}."""
    moved = {}
    for client, d in data.items():
        if client in PROTECTED:
            continue
        for r in d["rows"]:
            label = r.get("reviewed_disease", "")
            if not label:
                continue
            old = r["local_path"]
            new = f"{target_dir(client, label)}/{os.path.basename(old)}"
            if new == old:
                continue
            src, dst = os.path.join(root, old), os.path.join(root, new)
            if os.path.exists(dst):
                raise FileExistsError(f"{new} already exists: not moving {old}")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.rename(src, dst)
            r["local_path"] = new
            moved[old] = new
    return moved


def rename_in_audit(root, moved):
    """Updates the moved paths in the CSVs of audit/duplicates (the hash cache stays valid)."""
    if not moved:
        return []
    pattern = re.compile("|".join(re.escape(k) for k in sorted(moved, key=len, reverse=True)) + r'(?=["\n,;]|$)')
    done = []
    for fn in AUDIT_FILES:
        path = os.path.join(root, "audit", "duplicates", fn)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        new_text = pattern.sub(lambda m: moved[m.group(0)], text)
        if new_text != text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new_text)
            done.append(fn)
    return done


# ---------------------------------------------------------------- 2. split

def min_side(r):
    w = r.get("width") or r.get("width_actual") or "0"
    h = r.get("height") or r.get("height_actual") or "0"
    return min(int(float(w)), int(float(h)))


def test_ok(r, args):
    return (r.get("background") == "field" and r.get("review_confidence") != "low" and not r.get("overlays")
            and r.get("training_only") != "yes" and min_side(r) >= args.min_side)


def capture_info(path):
    """(camera, date and time of capture) from EXIF, or None if missing."""
    if Image is None:
        return None
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            date = exif.get_ifd(0x8769).get(36867) or exif.get(306)
            camera = f"{exif.get(271, '')} {exif.get(272, '')}".replace("\x00", "").strip()
            when = datetime.datetime.strptime(str(date).replace("\x00", "").strip()[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None
    return camera, when


def burst_links(root, rows, args):
    """Pairs of burst shots: same camera, same label, at most --burst-seconds apart.

    Calibrated by eye on peach: consecutive photos with the same label less than 30 s apart almost always show
    the same fruit or the same plant reframed, even when the perceptual hashes are far apart; consecutive
    photos with different labels are different subjects. The time alone is not enough: in the field photos are
    taken continuously and without the label the chains would cover whole sessions.
    """
    if not args.burst_seconds:
        return []
    with ThreadPoolExecutor(args.workers) as ex:
        info = list(ex.map(lambda r: capture_info(os.path.join(root, r["local_path"])), rows))
    shots = sorted(((i[0], i[1], r["sha256"], r) for r, i in zip(rows, info) if i), key=lambda s: s[:3])
    return [(ra["sha256"], rb["sha256"]) for (ca, ta, _, ra), (cb, tb, _, rb) in zip(shots, shots[1:])
            if ca == cb and (tb - ta).total_seconds() <= args.burst_seconds
            and ra["reviewed_disease"] == rb["reviewed_disease"]]


def split_groups(rows, links):
    """Groups to keep in the same split: same duplicate_group or burst shots (union-find on the SHA-256)."""
    parent = {r["sha256"]: r["sha256"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for r in rows:
        if r.get("duplicate_group"):
            links.append((first.setdefault(r["duplicate_group"], r["sha256"]), r["sha256"]))
    for a, b in links:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[find(r["sha256"])].append(r)
    return [sorted(g, key=lambda r: r["sha256"]) for g in groups.values()]


def assign_splits(data, args):
    """Assigns split_saw; keeps those already present unless --reset. Returns the counts of the changes."""
    stats = collections.Counter()
    for client, d in data.items():
        usable = []
        for r in d["rows"]:
            previous = "" if args.reset else r.get("split_saw", "")
            label = r.get("reviewed_disease", "")
            reason = (f"label {label}" if label else "not reviewed") if label not in USABLE \
                else OVERLAYS_EXCLUDED.get(r.get("overlays"), "") or r.get("exclusion", "")
            if reason:
                if previous == "test":
                    stats["left the test set (now excluded)"] += 1
                r["split_saw"], r["split_reason"], r["split_group"] = "excluded", reason, ""
                continue
            r["split_reason"] = ""
            r["_prev"] = previous if previous in SPLITS else ""
            usable.append(r)
        # stratum = label and host, so that every host (e.g. healthy plum) has its own test quota
        by_label = collections.defaultdict(list)
        for members in split_groups(usable, burst_links(args.root, usable, args)):
            for r in members:
                # stable key: it depends neither on the numbering G0001... nor on the paths
                r["split_group"] = "S" + members[0]["sha256"][:10]
            votes = collections.Counter(r["_prev"] for r in members if r["_prev"])
            prev = set(votes)
            split = None
            if prev:
                # the majority split wins (on a tie test, then val), so as little as possible moves;
                # test is kept only if the whole group is eligible
                order = {"test": 0, "val": 1, "train": 2}
                split = min(votes, key=lambda s: (-votes[s], order[s]))
                if split == "test" and not all(test_ok(r, args) for r in members):
                    split = "val"
                if len(prev) > 1 or prev != {split}:
                    stats["groups with different splits realigned"] += 1
                    if "test" in prev and split != "test":
                        stats["groups that left the test set"] += 1
                for r in members:
                    r["split_saw"] = split
            label = collections.Counter(r["reviewed_disease"] for r in members).most_common(1)[0][0]
            host = collections.Counter(r.get("host", "") for r in members).most_common(1)[0][0]
            by_label[(label, host)].append((members, split))
        for (label, host), glist in sorted(by_label.items()):
            n = sum(len(g) for g, _ in glist)
            target = {"test": round(n * args.test), "val": round(n * args.val)}
            count = {s: sum(len(g) for g, split in glist if split == s) for s in ("test", "val")}
            new = sorted((g for g, split in glist if split is None), key=lambda g: g[0]["sha256"])
            seed = f"{args.seed}|{SEED_NAMES.get(client, client)}|{SEED_NAMES.get(label, label)}|{host}"
            random.Random(seed).shuffle(new)
            for g in new:
                split = "train"
                for s in ("test", "val"):
                    if s == "test" and not all(test_ok(r, args) for r in g):
                        continue
                    if count[s] < target[s] and count[s] + len(g) <= target[s] + 2:
                        split = s
                        break
                if split != "train":
                    count[split] += len(g)
                for r in g:
                    r["split_saw"] = split
                stats["images assigned now"] += len(g)
    return stats


def snapshots(root, data, name=None):
    """With name, saves audit/test_<name>.csv; always checks that the images of the snapshots are still in the test."""
    rows = [{"client": c, "local_path": r["local_path"], "sha256": r["sha256"], "disease": r["reviewed_disease"],
             "host": r.get("host", ""), "organ": r.get("organ", "")}
            for c, d in data.items() for r in d["rows"] if r["split_saw"] == "test"]
    audit = os.path.join(root, "audit")
    if name:
        path = os.path.join(audit, f"test_{name}.csv")
        if os.path.exists(path):
            raise FileExistsError(f"{path} already exists: choose another name for the snapshot")
        write_csv(path, rows, list(rows[0]))
        print(f"Test snapshot: {path} ({len(rows)} images)", file=sys.stderr)
    in_test = {r["sha256"] for r in rows}
    report = {}
    for fn in sorted(os.listdir(audit)):
        if fn.startswith("test_") and fn.endswith(".csv"):
            snap = read_csv(os.path.join(audit, fn))
            gone = [s for s in snap if s["sha256"] not in in_test]
            report[fn] = (len(snap) - len(gone), len(snap))
            msg = f"{fn}: {len(snap) - len(gone)}/{len(snap)} images still in the test"
            if gone:
                msg += " — LEFT: " + ", ".join(s["local_path"] for s in gone[:10]) + (" ..." if len(gone) > 10 else "")
            print(msg, file=sys.stderr)
    return report


def summary(data):
    rows = []
    for client, d in data.items():
        cnt = collections.Counter((r.get("reviewed_disease") or "-", r["split_saw"]) for r in d["rows"])
        for label in sorted({k[0] for k in cnt}):
            row = {"client": client, "label": label}
            row.update({s: cnt.get((label, s), 0) for s in SPLITS + ("excluded",)})
            rows.append(row)
    return rows


def main(argv=None):
    """From a terminal it reads the arguments from the command line; in an interactive session use main([...])."""
    if argv is None and in_interactive():
        argv = []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=default_root(), help="repository root (default: the folder above scripts/)")
    ap.add_argument("--test", type=float, default=0.2, help="test fraction per client and label")
    ap.add_argument("--val", type=float, default=0.1, help="validation fraction per client and label")
    ap.add_argument("--min-side", type=int, default=224, help="minimum shorter side for the test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-move", action="store_true", help="do not move the images of the new clients")
    ap.add_argument("--burst-seconds", type=int, default=30,
                    help="maximum seconds between two burst shots to keep together (0 = do not use EXIF)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reset", action="store_true", help="recompute the whole split, including what is already assigned")
    ap.add_argument("--snapshot", metavar="NAME", help="save the list of the test in audit/test_<NOME>.csv")
    args = ap.parse_args(argv)

    data = load(args.root)
    folder = backup(args.root, data)
    moved, audit = {}, []
    if not args.no_move:
        moved = move_files(args.root, data)
        audit = rename_in_audit(args.root, moved)
    stats = assign_splits(data, args)
    for d in data.values():
        fields = d["fields"] + [c for c in ("split_saw", "split_reason", "split_group") if c not in d["fields"]]
        write_csv(os.path.join(args.root, d["file"]), d["rows"], fields)
    snaps = snapshots(args.root, data, args.snapshot)
    for k, v in stats.items():
        print(f"{k}: {v}", file=sys.stderr)

    rows = summary(data)
    out = os.path.join(args.root, "audit", "splits.csv")
    write_csv(out, rows, ["client", "label"] + list(SPLITS) + ["excluded"])
    print(f"Copy of the manifests in {folder}", file=sys.stderr)
    print(f"Moved images: {len(moved)}" + (f" (paths updated in {', '.join(audit)})" if audit else ""),
          file=sys.stderr)
    tot = collections.Counter()
    for r in rows:
        if r["label"] in USABLE:
            for s in SPLITS:
                tot[(r["label"], s)] += r[s]
    print(f"{'label':<17}" + "".join(f"{s:>7}" for s in SPLITS), file=sys.stderr)
    for label in sorted({k[0] for k in tot}):
        print(f"{label:<17}" + "".join(f"{tot[(label, s)]:>7}" for s in SPLITS), file=sys.stderr)
    print(f"Summary per client: {out}", file=sys.stderr)
    return {"moved": moved, "summary": rows, "stats": stats, "snapshots": snaps}


# %%
if __name__ == "__main__":
    res = main()
