#!/usr/bin/env python3
"""Standardises the metadata of all manifests according to the vocabulary of check_dataset.py (VOCAB, COMMON_FIELDS).

- Common columns: every manifest has client, dataset, license, attribution, source_url, training_only, country, width,
  height and the review columns. The original columns of peach and PlantSeg (class, License, URL, Split,
  width_actual...) are left unchanged: the new ones are normalised copies.
- license: SPDX identifiers (CC0-1.0, CC-BY-4.0, CC-BY-NC-4.0...). iNaturalist uses the 4.0 licences; PlantSeg
  does not state the version ("CC-BY-NC"); peach has no licence ("unknown").
- attribution: for data sets without a per-photo author, the citation of the data set.
- country: two-letter ISO 3166-1 code. For iNaturalist it is taken from the observation (country-level place_ids,
  iNaturalist API, cache in audit/inat_countries.csv), because place_guess also contains city and postcode.
- empty host -> unknown; non-fruit hosts -> other. organ: multiple values in the order leaf;fruit;flower;shoot;plant.
- causal_agent: uniform names per disease.
- training_only: yes for the NC/ND licences of the imported clients; a "yes" set by hand (licence that cannot be
  verified, e.g. roboflow_kiwi) is kept. For peach and PlantSeg it is not filled in: the choice would change the
  test and has to be made separately (see README).

Command-line use (from the repository root):
    python3 scripts/standardize_metadata.py            # apply (copy of the manifests in backup_metadata_<date>/)
    python3 scripts/standardize_metadata.py --dry-run  # only show what would change

Interactive use:
    res = main(["--dry-run"])

Run it again after every dedup_and_search.py --import. The images are not touched.
"""

import argparse
import collections
import csv
import datetime
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request

_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
for _p in (_here, os.path.join(_here, "scripts")):
    if os.path.exists(os.path.join(_p, "check_dataset.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
from check_dataset import (HOSTS, ORGANS, default_root, in_interactive, manifest_files, metadata_issues,  # noqa: E402
                           read_csv, write_csv)

DATASETS = {
    "peach": ("PeachDiseaseVisionDB", "PeachDiseaseVisionDB (github.com/sandragarcia-hue/PeachDiseaseVisionDB)"),
    "plantseg": ("PlantSeg", "PlantSeg (Wei et al. 2024, arXiv:2409.04038)"),
    "plantdoc": ("PlantDoc", "Singh et al. 2020, PlantDoc: A Dataset for Visual Plant Disease Detection (CoDS-COMAD)"),
    "applescabfds": ("AppleScabFDs", "Kodors et al. 2021, AppleScabFDs, Institute of Horticulture (LatHort), "
                                     "Agronomy Research 19(2), doi:10.15159/AR.21.045"),
    "inaturalist": ("iNaturalist", ""),
    "bugwood": ("Bugwood", ""),
    "wikimedia_commons": ("Wikimedia Commons", ""),
    "plantseg_v2": ("PlantSeg v2", "PlantSeg v2 (Wei et al. 2024, arXiv:2409.04038; Zenodo 10.5281/zenodo.13958858)"),
    "diamos": ("DiaMOS Plant", "Fenu & Malloci 2021, DiaMOS Plant (AgriEngineering 3(4), doi:10.3390/agriengineering3040056; "
                               "Zenodo 10.5281/zenodo.5557313), CC BY 4.0"),
    "figure_cc_by": ("Figures from CC BY articles", ""),
    "theses_oa": ("Open-access theses", "Figures from PhD theses deposited in institutional repositories under a Creative Commons licence that allows "
                "derivative works: Tudela 2023 (INTA / Univ. Nacional de Quilmes, CC BY-NC-SA 4.0, mancha marron del peral, Alto Valle, Argentina)"),
    "roboflow_kiwi": ("Roboflow 猕猴桃病害", "Roboflow Universe, project \"猕猴桃病害\" (songsong-yl16f/-jolaz), v1; "
                      "licence CC BY 4.0 declared by the uploader, cannot be verified (photos of the canker class taken from the web)"),
    "nzdl": ("NZDLPlantDisease-v1", "Saleem, Potgieter & Arif 2022, A Performance-Optimized Deep Learning-Based Plant Disease "
             "Detection Approach for Horticultural Crops of New Zealand, IEEE Access 10, doi:10.1109/ACCESS.2022.3201104; "
             "dataset NZDLPlantDisease-v1 (github.com/kmarif/NZDLPlantDisease-v1, Massey University), Apache-2.0"),
}
LICENSE_MAP = {
    ("inaturalist", "CC0"): "CC0-1.0", ("inaturalist", "CC-BY"): "CC-BY-4.0", ("inaturalist", "CC-BY-NC"): "CC-BY-NC-4.0",
    ("plantseg", "CC0"): "CC0-1.0", ("plantseg", "CC-BY-NC"): "CC-BY-NC",
    ("peach", ""): "unknown",
}
AGENTS = {"leaf_curl": "Taphrina deformans", "sharka": "Plum pox virus", "peach_scab": "Venturia carpophila",
          "psa": "Pseudomonas syringae pv. actinidiae", "brown_spot": "Stemphylium vesicarium"}
NOT_FRUIT_HOSTS = {"willow"}
# English country names returned by the iNaturalist API -> ISO 3166-1
COUNTRY_ISO = {
    "Albania": "AL", "Austria": "AT", "Belarus": "BY", "Belgium": "BE", "Bosnia and Herzegovina": "BA",
    "Bulgaria": "BG", "Canada": "CA", "China": "CN", "Croatia": "HR", "Cyprus": "CY", "Czech Republic": "CZ",
    "Czechia": "CZ", "Denmark": "DK", "Estonia": "EE", "Finland": "FI", "France": "FR", "Georgia": "GE",
    "Germany": "DE", "Greece": "GR", "Hungary": "HU", "Ireland": "IE", "Israel": "IL", "Italy": "IT", "Japan": "JP",
    "Kazakhstan": "KZ", "Kosovo": "XK", "Latvia": "LV", "Lithuania": "LT", "Luxembourg": "LU", "Malta": "MT",
    "Moldova": "MD", "Montenegro": "ME", "Netherlands": "NL", "New Zealand": "NZ", "North Macedonia": "MK",
    "Norway": "NO", "Poland": "PL", "Portugal": "PT", "Romania": "RO", "Russia": "RU", "Serbia": "RS",
    "Slovakia": "SK", "Slovenia": "SI", "South Africa": "ZA", "South Korea": "KR", "Korea": "KR", "Spain": "ES",
    "Sweden": "SE", "Switzerland": "CH", "Taiwan": "TW", "Turkey": "TR", "Türkiye": "TR", "Ukraine": "UA",
    "United Kingdom": "GB", "United States": "US", "Australia": "AU", "Chile": "CL", "Argentina": "AR",
    "Mexico": "MX", "Brazil": "BR", "India": "IN", "Iran": "IR", "Armenia": "AM", "Azerbaijan": "AZ",
    "Uzbekistan": "UZ", "Kyrgyzstan": "KG", "Tajikistan": "TJ", "Morocco": "MA", "Tunisia": "TN", "Algeria": "DZ",
    "Egypt": "EG", "Lebanon": "LB", "Iceland": "IS", "Andorra": "AD", "Monaco": "MC", "Liechtenstein": "LI",
    "Colombia": "CO", "Thailand": "TH", "Nepal": "NP", "Uruguay": "UY",
}
USER_AGENT = "SOW-RES dataset audit"


def inat_get(path, params=None):
    url = "https://api.inaturalist.org/v1/" + path + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            if attempt == 2:
                raise
            print(f"  iNaturalist error ({e}), retrying...", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
        finally:
            time.sleep(1)  # at most ~1 request per second


def inat_countries(obs_ids, cache_path):
    """{observation id: ISO code} from the iNaturalist API, with an on-disk cache."""
    cache = {r["observation"]: r["country"] for r in read_csv(cache_path)} if os.path.exists(cache_path) else {}
    todo = sorted(set(obs_ids) - set(cache))
    if todo:
        print(f"Asking iNaturalist for the country of {len(todo)} observations...", file=sys.stderr)
        places = {}
        for i in range(0, len(todo), 200):
            for o in inat_get("observations", {"id": ",".join(todo[i:i + 200]), "per_page": 200})["results"]:
                places[str(o["id"])] = o.get("place_ids") or []
        level0 = {}
        ids = sorted({p for ps in places.values() for p in ps})
        for i in range(0, len(ids), 100):
            for p in inat_get("places/" + ",".join(map(str, ids[i:i + 100])))["results"]:
                if p.get("admin_level") == 0:
                    level0[p["id"]] = p["name"]
        unknown = collections.Counter()
        for obs in todo:
            names = [level0[p] for p in places.get(obs, []) if p in level0]
            iso = COUNTRY_ISO.get(names[0], "") if names else ""
            if names and not iso:
                unknown[names[0]] += 1
            cache[obs] = iso
        if unknown:
            print("  countries without an ISO code in COUNTRY_ISO: " + ", ".join(unknown), file=sys.stderr)
        write_csv(cache_path, [{"observation": k, "country": v} for k, v in sorted(cache.items())], ["observation", "country"])
    return cache


def canonical_organ(value):
    parts = [p for p in value.split(";") if p]
    known = sorted({p for p in parts if p in ORGANS}, key=ORGANS.index)
    return ";".join(known + [p for p in parts if p not in ORGANS])


def standardize(client, rows, fields, countries):
    """Normalises the rows in place; returns the updated columns and a counter of the changes."""
    changes = collections.Counter()
    dataset, citation = DATASETS.get(client, (client, ""))

    def put(r, col, value):
        if r.get(col, None) != value:
            changes[col] += 1
            r[col] = value

    for r in rows:
        put(r, "client", client)
        put(r, "dataset", r.get("dataset") or dataset)
        raw_lic = r.get("license") or r.get("License") or ""
        put(r, "license", LICENSE_MAP.get((client, raw_lic), raw_lic or "unknown"))
        put(r, "attribution", r.get("attribution") or citation)
        put(r, "source_url", r.get("source_url") or r.get("URL", ""))
        if client not in ("peach", "plantseg"):
            nc = any(x in r["license"].split("-") for x in ("NC", "ND"))
            # a "yes" set by hand (licence that cannot be verified) must not be cleared
            put(r, "training_only", "yes" if nc or r.get("training_only") == "yes" else "")
        else:
            r.setdefault("training_only", "")
        put(r, "width", r.get("width") or r.get("width_actual", ""))
        put(r, "height", r.get("height") or r.get("height_actual", ""))
        if client == "inaturalist":
            put(r, "country", countries.get(r["source_url"].rstrip("/").rsplit("/", 1)[-1], ""))
        else:
            r.setdefault("country", "")
        host = r.get("host", "")
        put(r, "host", "unknown" if not host else "other" if host in NOT_FRUIT_HOSTS else host)
        if r["host"] not in HOSTS:
            print(f"  {client}: host '{r['host']}' not in the vocabulary ({r['local_path']})", file=sys.stderr)
        put(r, "organ", canonical_organ(r.get("organ", "")))
        label = r.get("reviewed_disease", "")
        if label in AGENTS and r.get("causal_agent") != AGENTS[label]:
            put(r, "causal_agent", AGENTS[label])
    for col in ("client", "dataset", "license", "attribution", "source_url", "training_only", "country", "width", "height"):
        if col not in fields:
            fields.append(col)
    return fields, changes


def main(argv=None):
    if argv is None and in_interactive():
        argv = []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=default_root(), help="repository root (default: the folder above scripts/)")
    ap.add_argument("--dry-run", action="store_true", help="does not write the manifests, only shows the changes")
    args = ap.parse_args(argv)

    files = manifest_files(args.root)
    data = {}
    for client, fn in files:
        path = os.path.join(args.root, fn)
        with open(path, newline="", encoding="utf-8") as f:
            fields = next(csv.reader(f))
        data[client] = (fn, fields, read_csv(path))
    obs = [r["source_url"].rstrip("/").rsplit("/", 1)[-1] for r in data.get("inaturalist", ("", [], []))[2]]
    countries = inat_countries(obs, os.path.join(args.root, "audit", "inat_countries.csv")) if obs else {}

    folder = os.path.join(args.root, f"backup_metadata_{datetime.date.today().isoformat()}")
    summary = {}
    for client, (fn, fields, rows) in data.items():
        fields, changes = standardize(client, rows, list(fields), countries)
        summary[fn] = dict(changes)
        print(f"{fn}: " + (", ".join(f"{k} {v}" for k, v in sorted(changes.items())) or "no changes"),
              file=sys.stderr)
        if args.dry_run or not changes:
            continue
        os.makedirs(folder, exist_ok=True)
        dst = os.path.join(folder, fn.replace(".csv", ".before_standard.csv"))
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(args.root, fn), dst)
        write_csv(os.path.join(args.root, fn), rows, fields)
    issues = [] if args.dry_run else metadata_issues(args.root)
    if not args.dry_run:
        print(f"Values still non-standard: {sum(i['images'] for i in issues)}", file=sys.stderr)
        for i in issues[:20]:
            print(f"  {i['file']} {i['column']} = {i['value']!r}: {i['images']}", file=sys.stderr)
    return {"changes": summary, "issues": issues}


# %%
if __name__ == "__main__":
    res = main()
