#!/usr/bin/env python3
"""Check of the metadata and of the coverage of the data set against the 6 diseases of the project.

Reads the manifests of the folder (peach_manifest.csv, plantseg_Metadata_clean.csv), checks
files, hashes, EXIF, masks and licences, and compares what is there with what is needed.

Command-line use (the output goes to audit unless --out is given):
    python3 scripts/check_dataset.py
    python3 scripts/check_dataset.py --verify-hash --check-masks
    python3 scripts/check_dataset.py --label-map audit/label_map.csv

Interactive use (IPython, Jupyter, VS Code Interactive Window):
    %run scripts/check_dataset.py                 # or "Run in Interactive Window"
    res = main(["--check-masks"])                 # run again with options
    res["coverage"], res["todo"], res["records"]  # results to explore

On the first run the script writes audit/label_map.csv with the mapping used: correct it by hand
(disease, host, organ) and run again with --label-map.

Requires only the standard library. With Pillow installed it also checks real sizes,
readability, EXIF (GPS, camera, date) and masks.
"""

import argparse
import collections
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

try:
    from PIL import Image
except ImportError:
    Image = None

# The 6 target diseases, with the hosts and organs on which the classifier must work.
TARGETS = {
    "brown_rot": {
        "name": "Brown rot (Monilinia spp.)",
        "hosts": ["peach", "apricot", "plum", "cherry"],
        "organs": ["flower", "fruit", "shoot"],
    },
    "leaf_curl": {
        "name": "Peach leaf curl (Taphrina deformans)",
        "hosts": ["peach"],
        "organs": ["leaf", "shoot"],
    },
    "scab": {
        "name": "Scab (Venturia inaequalis / V. pirina)",
        "hosts": ["apple", "pear"],
        "organs": ["leaf", "fruit"],
    },
    "sharka": {
        "name": "Sharka (Plum pox virus)",
        "hosts": ["peach", "apricot", "plum"],
        "organs": ["leaf", "fruit"],
    },
    "psa": {
        "name": "Bacterial canker of kiwifruit (Pseudomonas syringae pv. actinidiae)",
        "hosts": ["kiwi"],
        "organs": ["leaf", "shoot", "flower"],
    },
    "brown_spot": {
        "name": "Brown spot of pear (Stemphylium vesicarium)",
        "hosts": ["pear"],
        "organs": ["fruit", "leaf"],
    },
}

# Initial mapping (source, original class) -> (disease, host, organ).
# "unknown_disease" = diseased but with no disease stated; "unknown" = organ not stated.
DEFAULT_LABEL_MAP = {
    ("peach", "Diseased_leaf"): ("unknown_disease", "peach", "leaf"),
    ("peach", "Diseased_peach"): ("unknown_disease", "peach", "fruit"),
    ("peach", "Healthy_leaf"): ("healthy", "peach", "leaf"),
    ("peach", "Healthy_peach"): ("healthy", "peach", "fruit"),
    ("plantseg", "apple_scab"): ("scab", "apple", "unknown"),
    ("plantseg", "peach_brown_rot"): ("brown_rot", "peach", "unknown"),
    ("plantseg", "peach_leaf_curl"): ("leaf_curl", "peach", "leaf"),
    ("plantseg", "plum_brown_rot"): ("brown_rot", "plum", "unknown"),
    ("plantseg", "plum_pox_virus"): ("sharka", "plum", "unknown"),
}

OPEN_LICENSES = {"CC0", "CC0-1.0", "PD", "PUBLIC DOMAIN", "CC-BY", "CC-BY-3.0", "CC-BY-3.0-US", "CC-BY-4.0", "CC-BY-SA",
                 "CC-BY-SA-3.0", "CC-BY-SA-4.0", "APACHE-2.0"}

# Vocabulary of the columns common to all manifests (scripts/standardize_metadata.py standardises them).
USABLE_LABELS = set(TARGETS) | {"healthy"}
LABELS = list(TARGETS) + ["healthy", "brown_rot_pome", "peach_scab", "other_disease", "insect_damage",
                          "to_verify", "unusable"]
HOSTS = ["peach", "apricot", "plum", "cherry", "almond", "apple", "pear", "quince", "loquat", "kiwi", "other", "unknown"]
ORGANS = ["leaf", "fruit", "flower", "shoot", "plant"]   # canonical order for multiple values ("leaf;fruit")
# SPDX identifiers; "CC-BY-NC" without version = PlantSeg, which does not state the version; "unknown" = no licence
LICENSES = ["CC0-1.0", "PD", "CC-BY-3.0", "CC-BY-3.0-US", "CC-BY-4.0", "CC-BY-SA-3.0", "CC-BY-SA-4.0", "CC-BY-NC-3.0",
            "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-NC-ND-4.0", "CC-BY-NC", "Apache-2.0", "unknown"]   # Apache-2.0 = NZDLPlantDisease-v1; PD = public domain (Wikimedia Commons)
VOCAB = {
    "reviewed_disease": LABELS,
    "host": HOSTS,
    "background": ["field", "lab", "composite", ""],
    "review_confidence": ["high", "mean", "low", ""],
    "overlays": ["", "watermark", "marks", "text", "boxes"],
    "split_saw": ["train", "val", "test", "excluded"],
    "training_only": ["", "yes"],
    "license": LICENSES,
}
COMMON_FIELDS = ["client", "dataset", "local_path", "sha256", "width", "height", "license", "attribution", "source_url",
                 "training_only", "country", "reviewed_disease", "causal_agent", "host", "organ", "background",
                 "review_confidence", "review_notes", "overlays", "duplicate_group", "split_group", "split_saw",
                 "split_reason"]


def manifest_files(root):
    """(client, file) of the manifests present: the two original ones and every <client>_manifest.csv."""
    out = [("peach", "peach_manifest.csv"), ("plantseg", "plantseg_Metadata_clean.csv")]
    out += [(fn[: -len("_manifest.csv")], fn) for fn in sorted(os.listdir(root))
            if fn.endswith("_manifest.csv") and fn != "peach_manifest.csv"]
    return [(c, fn) for c, fn in out if os.path.exists(os.path.join(root, fn))]


def metadata_issues(root):
    """Non-standard values in the common columns: one row per (file, column, value) with the number of images."""
    issues = collections.Counter()
    for _, fn in manifest_files(root):
        rows = read_csv(os.path.join(root, fn))
        for col in COMMON_FIELDS:
            if rows and col not in rows[0]:
                issues[(fn, col, "missing column")] += len(rows)
        for r in rows:
            for col, allowed in VOCAB.items():
                if col in r and r[col] not in allowed:
                    issues[(fn, col, r[col])] += 1
            organ = r.get("organ", "")
            parts = organ.split(";") if organ else []
            if any(p not in ORGANS for p in parts) or parts != sorted(set(parts), key=ORGANS.index):
                issues[(fn, "organ", organ)] += 1
            country = r.get("country", "")
            if country and not (len(country) == 2 and country.isupper()):
                issues[(fn, "country", country)] += 1
            if r.get("reviewed_disease") in USABLE_LABELS and not r.get("background"):
                issues[(fn, "background", "empty on a usable image")] += 1
            lic = r.get("license", "")
            if lic and lic != "unknown" and not r.get("attribution", "").strip():
                issues[(fn, "attribution", "empty with a CC licence")] += 1
    return [{"file": f, "column": c, "value": v, "images": n} for (f, c, v), n in sorted(issues.items())]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def revised(r):
    """Per-image labels added by the review (columns reviewed_disease, host, organ...), if present."""
    return {
        "rev_pathology": r.get("reviewed_disease", ""),
        "rev_host": r.get("host", ""),
        "rev_organ": r.get("organ", ""),
        "background": r.get("background", ""),
        "rev_confidence": r.get("review_confidence", ""),
        "modified": r.get("modified_in_review", ""),
    }


def load_records(root):
    """Normalises the manifests of the sources into a single list of records."""
    records = []
    path = os.path.join(root, "peach_manifest.csv")
    if os.path.exists(path):
        for r in read_csv(path):
            records.append({
                "source": "peach",
                "dataset": "PeachDiseaseVisionDB",
                "orig_class": r["class"],
                "path": r["local_path"],
                "mask": "",
                "sha256": r["sha256"],
                "width": r["width"],
                "height": r["height"],
                "license": r.get("license", ""),
                "split": r.get("split_saw", ""),
                "url": r.get("source_url", ""),
                **revised(r),
            })
    path = os.path.join(root, "plantseg_Metadata_clean.csv")
    if os.path.exists(path):
        for r in read_csv(path):
            records.append({
                "source": "plantseg",
                "dataset": "PlantSeg",
                "orig_class": r["class"],
                "path": r["local_path"],
                "mask": r["local_mask_path"],
                "sha256": r["sha256"],
                "width": r["width_actual"],
                "height": r["height_actual"],
                "license": r.get("license") or r["License"],
                # split_saw (make_splits.py) replaces the original split, which has near duplicates across train and test
                "split": r.get("split_saw") or r["Split"],
                "url": r["URL"],
                **revised(r),
            })
    # Other clients: a folder and a <client>_manifest.csv for every source added with dedup_and_search.py --import
    for fn in sorted(os.listdir(root)):
        if not fn.endswith("_manifest.csv") or fn == "peach_manifest.csv":
            continue
        client = fn[: -len("_manifest.csv")]
        for r in read_csv(os.path.join(root, fn)):
            records.append({
                "source": client,
                "dataset": client,
                "orig_class": r["source_label"],
                "path": r["local_path"],
                "mask": "",
                "sha256": r["sha256"],
                "width": r["width"],
                "height": r["height"],
                "license": r.get("license", ""),
                "split": r.get("split_saw") or r.get("split", ""),
                "url": r.get("source_url", ""),
                "src_host": r.get("source_host", ""),
                "src_organ": r.get("source_organ", ""),
                **revised(r),
            })
    return records


def load_label_map(path):
    if not path:
        return dict(DEFAULT_LABEL_MAP)
    label_map = {}
    for r in read_csv(path):
        label_map[(r["source"], r["orig_class"])] = (r["pathology"], r["host"], r["organ"])
    return label_map


def map_label(label_map, source, orig_class, src_host="", src_organ=""):
    """(disease, host, organ) from the per-class map; for the new clients the label of the source applies."""
    if (source, orig_class) in label_map:
        return label_map[(source, orig_class)]
    if orig_class in TARGETS or orig_class == "healthy":
        return orig_class, src_host or "unknown", src_organ or "unknown"
    return "unmapped", "unknown", "unknown"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(rec, root, verify_hash, check_masks):
    """Checks on a single file: existence, hash, readability, size, EXIF, mask."""
    out = {"exists": False, "hash_ok": "", "readable": "", "real_size": "", "size_mismatch": "",
           "gps": "", "camera": "", "date": "", "mask_exists": "", "mask_ok": "", "mask_ratio": ""}
    full = os.path.join(root, rec["path"])
    if not os.path.exists(full):
        return out
    out["exists"] = True
    if verify_hash:
        out["hash_ok"] = sha256_of(full) == rec["sha256"]
    if Image is not None:
        try:
            with Image.open(full) as im:
                im.verify()
            with Image.open(full) as im:
                w, h = im.size
                out["readable"] = True
                out["real_size"] = f"{w}x{h}"
                out["size_mismatch"] = (str(w), str(h)) != (rec["width"], rec["height"])
                exif = im.getexif()
                out["gps"] = bool(exif.get_ifd(0x8825))
                # some cameras fill the EXIF fields with null characters, which the csv module of Python 3.10 rejects
                make = str(exif.get(271, "")).replace("\x00", "").strip()
                model = str(exif.get(272, "")).replace("\x00", "").strip()
                out["camera"] = f"{make} {model}".strip()
                date = exif.get_ifd(0x8769).get(36867) or exif.get(306) or ""
                out["date"] = str(date).replace("\x00", "")[:10].replace(":", "-")
        except Exception:
            out["readable"] = False
    if rec["mask"]:
        mfull = os.path.join(root, rec["mask"])
        out["mask_exists"] = os.path.exists(mfull)
        if check_masks and out["mask_exists"] and Image is not None and out["readable"]:
            try:
                with Image.open(mfull) as m:
                    m = m.convert("L")
                    hist = m.histogram()
                    ratio = 1 - hist[0] / (m.size[0] * m.size[1])
                    out["mask_ratio"] = round(ratio, 4)
                    out["mask_ok"] = f"{m.size[0]}x{m.size[1]}" == out["real_size"] and ratio > 0
            except Exception:
                out["mask_ok"] = False
    return out


def session_of(rec):
    if not rec.get("camera") and not rec.get("date"):
        return "no_exif"
    return f"{rec.get('camera') or '?'} | {rec.get('date') or '?'}"


def coverage(records, args):
    rows = []
    for key, t in TARGETS.items():
        # images excluded by make_splits.py (watermark, drawn marks) do not count towards coverage
        recs = [r for r in records if r["pathology"] == key and r["split"] != "excluded"]
        sources = sorted({r["dataset"] for r in recs})
        hosts = collections.Counter(r["host"] for r in recs)
        # an image can show several organs (e.g. "fruit;leaf")
        organs = collections.Counter(o for r in recs for o in r["organ"].split(";"))
        splits = collections.Counter(r["split"] or "none" for r in recs)
        licenses = collections.Counter(r["license"] or "unknown" for r in recs)
        missing_hosts = [h for h in t["hosts"] if h not in hosts]
        missing_organs = [o for o in t["organs"] if o not in organs]
        n = len(recs)
        if n == 0:
            status = "MISSING"
        elif n < args.min_per_class:
            status = "INSUFFICIENT"
        elif len(sources) < args.min_sources:
            status = "ONE_ONLY_ORIGIN"
        elif missing_hosts or missing_organs:
            status = "GAPS_HOST_ORGAN"
        else:
            status = "OK"
        rows.append({
            "pathology": key,
            "name": t["name"],
            "status": status,
            "images": n,
            "missing_to_min": max(0, args.min_per_class - n),
            "sources": len(sources),
            "source_names": "; ".join(sources),
            "hosts": "; ".join(f"{h}={c}" for h, c in hosts.most_common()),
            "missing_hosts": "; ".join(missing_hosts),
            "organs": "; ".join(f"{o}={c}" for o, c in organs.most_common()),
            "missing_organs": "; ".join(missing_organs),
            "test_images": sum(c for s, c in splits.items() if s.lower() == "test"),
            "splits": "; ".join(f"{s}={c}" for s, c in splits.most_common()),
            "licenses": "; ".join(f"{l}={c}" for l, c in licenses.most_common()),
            "not_open_license": sum(c for l, c in licenses.items() if l.upper() not in OPEN_LICENSES),
        })
    return rows


def session_confounding(records):
    """For every source with EXIF: how much each shooting session is dominated by a single label.

    Dominance is measured on the mapped disease (e.g. healthy / unknown_disease), not on the original
    class: a session with only healthy leaves and fruits is still unbalanced."""
    rows = []
    by_source = collections.defaultdict(list)
    for r in records:
        by_source[r["dataset"]].append(r)
    for dataset, recs in by_source.items():
        if not any(r["session"] != "no_exif" for r in recs):
            continue
        table = collections.defaultdict(collections.Counter)
        labels = collections.defaultdict(collections.Counter)
        for r in recs:
            table[r["session"]][r["orig_class"]] += 1
            labels[r["session"]][r["pathology"]] += 1
        for session, classes in sorted(table.items()):
            total = sum(classes.values())
            top_class, top = labels[session].most_common(1)[0]
            rows.append({
                "dataset": dataset,
                "session": session,
                "images": total,
                "classes": "; ".join(f"{c}={n}" for c, n in classes.most_common()),
                "dominant_class": top_class,
                "dominant_share": round(top / total, 2),
            })
    return rows


def build_todo(records, cov, sessions, args, stats):
    todo = []

    def add(priority, area, issue, remedy):
        todo.append({"priority": priority, "area": area, "issue": issue, "remedy": remedy})

    for c in cov:
        if c["status"] == "MISSING":
            add("HIGH", c["pathology"], f"{c['name']}: no images",
                "Targeted collection campaigns, regional plant health service, direct requests to the authors, GBIF/iNaturalist")
        elif c["status"] == "INSUFFICIENT":
            add("HIGH", c["pathology"], f"{c['name']}: {c['images']} images, {c['missing_to_min']} short of the threshold {args.min_per_class}",
                "Add independent sources and field images")
        if c["images"] and c["sources"] < args.min_sources:
            add("MEDIUM", c["pathology"], f"{c['name']}: a single source ({c['source_names']})",
                "At least a second independent source is needed, otherwise the test measures the data set and not the disease")
        if c["images"] and c["missing_hosts"]:
            add("MEDIUM", c["pathology"], f"{c['name']}: missing hosts {c['missing_hosts']}",
                "Look for images on the missing hosts (relevant for Emilia-Romagna)")
        if c["images"] and c["missing_organs"]:
            add("MEDIUM", c["pathology"], f"{c['name']}: organs missing or not annotated ({c['missing_organs']})",
                "Annotate the organ in label_map or per image; acquire the missing organs")
        if c["images"] and c["test_images"] < args.min_test:
            add("MEDIUM", c["pathology"], f"{c['name']}: only {c['test_images']} images in the test set",
                f"Bring the test set to at least {args.min_test} images to get reliable accuracy estimates")
        if c["not_open_license"]:
            add("MEDIUM", c["pathology"], f"{c['name']}: {c['not_open_license']} images with a non-open or unknown licence",
                "Cannot be republished in the data set with a DOI: cite them or replace them with own images")

    if stats["unknown_disease"]:
        add("HIGH", "labels", f"{stats['unknown_disease']} 'diseased' images without a disease",
            "Relabelling by an expert (disease, host, organ) and update of label_map.csv")
    if stats["to_verify"]:
        add("HIGH", "labels", f"{stats['to_verify']} images marked 'to_verify' by the review",
            "Check by an agronomist/plant pathologist; until confirmed, exclude them from training and test")
    if stats["low_confidence"]:
        add("MEDIUM", "labels", f"{stats['low_confidence']} images with low confidence in the review",
            "Have the label confirmed by an expert before the final training")
    if stats["not_reviewed"]:
        add("HIGH", "labels", f"{stats['not_reviewed']} images of the new clients with the source label only",
            "Visual review (disease, host, organ, background) as for peach and PlantSeg before training")
    if stats["lab_or_composite"]:
        add("MEDIUM", "domain", f"{stats['lab_or_composite']} laboratory or composite images (text, logos, several panels)",
            "Consider excluding them from the field test or cropping the useful panels")
    if stats["unmapped"]:
        add("HIGH", "labels", f"{stats['unmapped']} images with an unmapped class",
            "Add the classes to label_map.csv and rerun with --label-map")
    for s in sessions:
        if s["images"] >= args.min_session and s["dominant_share"] >= args.max_session_share:
            add("HIGH", "split", f"{s['dataset']}: session '{s['session']}' contains almost only {s['dominant_class']} ({s['images']} images, {int(s['dominant_share'] * 100)}%)",
                "Risk that the model learns camera/date: split by session and balanced healthy/diseased acquisitions")
    if stats["gps"]:
        add("HIGH", "privacy", f"{stats['gps']} images with GPS coordinates in the EXIF",
            "Remove the GPS (e.g. exiftool -gps:all= ) before any publication")
    if stats["no_license"]:
        add("MEDIUM", "licences", f"{stats['no_license']} images without a per-photo licence",
            "Ask the owners of the data set for licence and provenance")
    if stats.get("bad_metadata"):
        add("MEDIUM", "metadata", f"{stats['bad_metadata']} non-standard values in the manifests (details in metadata_issues.csv)",
            "Rerun scripts/standardize_metadata.py; the values that remain must be corrected by hand")
    for key, label, remedy in [
        ("missing_files", "files listed in the manifests but absent", "Restore from the original ZIPs"),
        ("hash_bad", "files with SHA-256 different from the manifest", "Copy again from the originals"),
        ("unreadable", "unreadable images", "Copy again or exclude"),
        ("size_mismatch", "images with dimensions different from the manifest", "Regenerate the manifest"),
        ("missing_masks", "missing masks", "Recover the masks from the PlantSeg originals"),
        ("bad_masks", "masks empty or of a size different from the image", "Check and recreate the masks"),
        ("small", f"images with shorter side < {args.min_side}px", "Consider excluding them: upscaling to 224px degrades the symptoms"),
        ("dup_sha", "exact duplicates left among the kept files", "Rerun the deduplication"),
    ]:
        if stats[key]:
            add("HIGH" if key in ("missing_files", "hash_bad", "unreadable") else "LOW", "integrita'",
                f"{stats[key]} {label}", remedy)
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    todo.sort(key=lambda t: order[t["priority"]])
    return todo


def write_report(path, args, records, cov, sessions, todo, stats):
    L = []
    L.append("# Data set check\n")
    L.append(f"Folder: `{os.path.abspath(args.root)}`  ")
    L.append(f"Images in the manifests: {len(records)}  ")
    L.append(f"Thresholds: at least {args.min_per_class} images, {args.min_sources} sources and {args.min_test} test images per disease.  ")
    checks = ["file existence"]
    if Image is not None:
        checks += ["readability", "size", "EXIF"]
    if args.verify_hash:
        checks.append("SHA-256")
    if args.check_masks:
        checks.append("mask content")
    L.append(f"Checks run: {', '.join(checks)}.")
    if Image is None:
        L.append("\n> Pillow not installed: EXIF, size and masks not checked.")
    L.append("\n## Coverage of the 6 diseases\n")
    L.append("| Disease | Status | Images | Sources | Hosts | Missing hosts | Missing organs | Test |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in cov:
        L.append(f"| {c['name']} | {c['status']} | {c['images']} | {c['sources']} | {c['hosts'] or '-'} | {c['missing_hosts'] or '-'} | {c['missing_organs'] or '-'} | {c['test_images']} |")
    L.append("\n## Other labels\n")
    other = collections.Counter((r["dataset"], r["orig_class"], r["pathology"]) for r in records if r["pathology"] not in TARGETS)
    for (d, c, p), n in sorted(other.items()):
        L.append(f"- {d} / {c}: {n} images -> `{p}`")
    L.append("\n## Shooting sessions (EXIF)\n")
    if sessions:
        big = [s for s in sessions if s["images"] >= args.min_session]
        L.append(f"Sessions with at least {args.min_session} images (all in `sessions.csv`).\n")
        L.append("| Dataset | Session | Images | Classes | Dominant label |")
        L.append("|---|---|---|---|---|")
        for s in big:
            L.append(f"| {s['dataset']} | {s['session']} | {s['images']} | {s['classes']} | {s['dominant_class']} {int(s['dominant_share'] * 100)}% |")
        small = len(sessions) - len(big)
        if small:
            L.append(f"\n{small} other smaller sessions, mostly single images from the web.")
    else:
        L.append("No EXIF information available.")
    L.append("\n## Integrity, privacy and licences\n")
    for k, v in stats.items():
        L.append(f"- {k}: {v}")
    L.append("\n## What is missing and how to remedy it\n")
    if not todo:
        L.append("No gaps found with the current thresholds.")
    for t in todo:
        L.append(f"- **[{t['priority']}] {t['area']}**: {t['issue']}. *Remedy:* {t['remedy']}.")
    L.append("\n## Output files\n")
    L.append("- `images.csv`: one row per image with mapped label and checks")
    L.append("- `coverage.csv`: coverage per disease")
    L.append("- `sessions.csv`: classes per shooting session")
    L.append("- `label_map.csv`: mapping used, to be corrected and passed with `--label-map`")
    L.append("- `todo.csv`: gaps with priority and remedy")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def default_root():
    """Repository root: the folder above scripts/ if the file is known, otherwise the current folder or its parent."""
    if "__file__" in globals():
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cwd = os.getcwd()
    if os.path.exists(os.path.join(cwd, "peach_manifest.csv")):
        return cwd
    return os.path.dirname(cwd)


def in_interactive():
    """True in IPython/Jupyter/VS Code Interactive Window, where sys.argv contains the arguments of the kernel."""
    return "ipykernel" in sys.modules or hasattr(sys, "ps1")


def main(argv=None):
    """From a terminal it reads the arguments from the command line.

    In an interactive session it is called with a list, for example
        res = main(["--check-masks"])
    and returns a dictionary with records, coverage, sessions, todo and stats.
    """
    if argv is None and in_interactive():
        argv = []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=default_root(), help="repository root (default: the folder above scripts/)")
    ap.add_argument("--out", help="output folder (default: <root>/audit)")
    ap.add_argument("--label-map", help="CSV source,orig_class,pathology,host,organ corrected by hand")
    ap.add_argument("--verify-hash", action="store_true", help="recompute the SHA-256 of every file (slow)")
    ap.add_argument("--check-masks", action="store_true", help="open the masks and check size and content")
    ap.add_argument("--min-per-class", type=int, default=300)
    ap.add_argument("--min-sources", type=int, default=2)
    ap.add_argument("--min-test", type=int, default=50)
    ap.add_argument("--min-side", type=int, default=224)
    ap.add_argument("--min-session", type=int, default=20, help="minimum size of a session to report")
    ap.add_argument("--max-session-share", type=float, default=0.8, help="share above which a session is unbalanced")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    args.out = args.out or os.path.join(args.root, "audit")

    records = load_records(args.root)
    if not records:
        raise FileNotFoundError(f"No manifest found in {args.root}: pass --root with the repository root")
    label_map = load_label_map(args.label_map)
    os.makedirs(args.out, exist_ok=True)

    print(f"Checking {len(records)} images with {args.workers} threads...", file=sys.stderr)
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda r: inspect(r, args.root, args.verify_hash, args.check_masks), records))
    for rec, res in zip(records, results):
        rec.update(res)
        rec["pathology"], rec["host"], rec["organ"] = map_label(
            label_map, rec["source"], rec["orig_class"], rec.get("src_host", ""), rec.get("src_organ", ""))
        # the per-image labels of the review take precedence over the per-class mapping
        if rec["rev_pathology"]:
            rec["pathology"] = rec["rev_pathology"]
            rec["host"] = rec["rev_host"] or rec["host"]
            rec["organ"] = rec["rev_organ"] or rec["organ"]
        rec["session"] = session_of(rec)
        size = rec["real_size"] or f"{rec['width']}x{rec['height']}"
        rec["min_side"] = min(int(x) for x in size.split("x"))

    sha_counts = collections.Counter(r["sha256"] for r in records)
    stats = {
        "missing_files": sum(not r["exists"] for r in records),
        "hash_bad": sum(r["hash_ok"] is False for r in records),
        "unreadable": sum(r["readable"] is False for r in records),
        "size_mismatch": sum(r["size_mismatch"] is True for r in records),
        "missing_masks": sum(r["mask_exists"] is False for r in records),
        "bad_masks": sum(r["mask_ok"] is False for r in records),
        "small": sum(r["min_side"] < args.min_side for r in records),
        "dup_sha": sum(c - 1 for c in sha_counts.values() if c > 1),
        "gps": sum(r["gps"] is True for r in records),
        "no_license": sum(r["license"] in ("", "unknown") for r in records),
        "unknown_disease": sum(r["pathology"] == "unknown_disease" for r in records),
        "unmapped": sum(r["pathology"] == "unmapped" for r in records),
        "to_verify": sum(r["pathology"] == "to_verify" for r in records),
        "low_confidence": sum(r["rev_confidence"] == "low" for r in records),
        "modified_in_review": sum(r["modified"] == "yes" for r in records),
        "lab_or_composite": sum(r["background"] in ("lab", "composite") for r in records),
        "not_reviewed": sum(not r["rev_pathology"] for r in records),
        "excluded_text": sum(r["split"] == "excluded" and r["pathology"] in list(TARGETS) + ["healthy"] for r in records),
    }
    issues = metadata_issues(args.root)
    stats["bad_metadata"] = sum(i["images"] for i in issues)
    write_csv(os.path.join(args.out, "metadata_issues.csv"), issues, ["file", "column", "value", "images"])
    cov = coverage(records, args)
    sessions = session_confounding(records)
    todo = build_todo(records, cov, sessions, args, stats)

    write_csv(os.path.join(args.out, "images.csv"), records,
              ["dataset", "orig_class", "pathology", "host", "organ", "split", "path", "mask", "sha256",
               "width", "height", "real_size", "min_side", "exists", "hash_ok", "readable", "size_mismatch",
               "gps", "camera", "date", "session", "mask_exists", "mask_ok", "mask_ratio", "license", "url",
               "background", "rev_confidence", "modified"])
    write_csv(os.path.join(args.out, "coverage.csv"), cov, list(cov[0].keys()))
    write_csv(os.path.join(args.out, "sessions.csv"), sessions,
              ["dataset", "session", "images", "classes", "dominant_class", "dominant_share"])
    classes = sorted({(r["source"], r["orig_class"]) for r in records})
    write_csv(os.path.join(args.out, "label_map.csv"),
              [dict(zip(["source", "orig_class", "pathology", "host", "organ"],
                        (s, c) + map_label(label_map, s, c))) for s, c in classes],
              ["source", "orig_class", "pathology", "host", "organ"])
    write_csv(os.path.join(args.out, "todo.csv"), todo, ["priority", "area", "issue", "remedy"])
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"images": len(records), "stats": stats,
                   "coverage": {c["pathology"]: {"status": c["status"], "images": c["images"]} for c in cov}},
                  f, indent=2, ensure_ascii=False)
    write_report(os.path.join(args.out, "report.md"), args, records, cov, sessions, todo, stats)

    for c in cov:
        print(f"{c['pathology']:<17} {c['status']:<22} {c['images']:>5} images", file=sys.stderr)
    print(f"Report: {os.path.abspath(os.path.join(args.out, 'report.md'))}", file=sys.stderr)
    return {"records": records, "coverage": cov, "sessions": sessions, "todo": todo, "stats": stats}


# %%
if __name__ == "__main__":
    res = main()
