"""Inventory of the figures showing symptoms in the CC BY articles of Europe PMC.
Usage: python3 -I epmc_figure_inventory.py OUTDIR
Writes OUTDIR/<pat>_articles.jsonl, OUTDIR/<pat>_figures.jsonl, OUTDIR/figure_candidates.csv"""
import csv, json, os, re, sys, time, urllib.request, urllib.parse, html
import xml.etree.ElementTree as ET
UA = "SOW-RES dataset research"
BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
def get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception as e:
            err = e; time.sleep(2 + 3*i)
    print("ERR", url, err, flush=True); return None
QUERIES = {
 "psa": '(TITLE:actinidiae OR ABSTRACT:actinidiae OR TITLE:"kiwifruit canker" OR ABSTRACT:"kiwifruit canker" OR TITLE:"kiwifruit bacterial canker" OR ABSTRACT:"kiwifruit bacterial canker" OR TITLE:"bacterial canker of kiwifruit" OR ABSTRACT:"bacterial canker of kiwifruit") AND OPEN_ACCESS:y AND LICENSE:"cc by" AND HAS_FT:y',
 "sharka": '(TITLE:"plum pox" OR ABSTRACT:"plum pox" OR TITLE:sharka OR ABSTRACT:sharka OR TITLE:"Potyvirus plumpoxi" OR ABSTRACT:"Potyvirus plumpoxi") AND OPEN_ACCESS:y AND LICENSE:"cc by" AND HAS_FT:y',
 "brown_spot": '(TITLE:"Stemphylium vesicarium" OR ABSTRACT:"Stemphylium vesicarium" OR TITLE:"brown spot of pear" OR ABSTRACT:"brown spot of pear" OR TITLE:"pear brown spot" OR ABSTRACT:"pear brown spot" OR TITLE:"Pleospora allii" OR ABSTRACT:"Pleospora allii") AND OPEN_ACCESS:y AND LICENSE:"cc by" AND HAS_FT:y',
}
SYMPT = ["symptom", "lesion", "canker", "exudate", "ooze", "necro", "spot", "chlorotic", "chlorosis", "halo", "wilt", "dieback",
         "die-back", "ring", "mosaic", "mottl", "deform", "discolor", "blight", "rot ", "rott", "sunken", "crack", "infected", "diseased",
         "disease sympt", "inoculated"]
ORGAN = ["leaf", "leaves", "fruit", "twig", "shoot", "branch", "trunk", "bark", "cane", "stem", "flower", "blossom", "bud", "petiole",
         "orchard", "field", "vine", "vineyard", "tree", "plant", "seedling", "kiwi", "plum", "peach", "apricot", "pear", "prunus", "actinidia", "pyrus"]
LAB = ["phylogen", "electrophores", "blot", "alignment", "genome", "primer", "qpcr", "rt-pcr", "colony", "colonies", "sds-page",
       "spectr", "chromatogr", "heatmap", "heat map", "boxplot", "box plot", "bar chart", "schematic", "workflow", "diagram",
       "crystal structure", "sequence", "expression", "venn", "pca", "principal component", "cluster", "network", "map of", "gel ",
       "plate", "petri", "medium", "agar", "in vitro", "ml ", "μm", "µm", "scale bar", "tem ", "sem ", "micrograph", "microscop",
       "hyph", "conidi", "spore", "cells", "biofilm", "growth curve", "od600", "population", "cfu", "log10", "dynamics", "model",
       "survey", "distribution", "sampling sites", "location", "geograph", "accuracy", "loss", "confusion matrix", "architecture",
       "yolo", "cnn", "feature map", "attention", "detection results", "bounding"]
def score(cap):
    c = cap.lower()
    s = sum(c.count(w) for w in SYMPT); o = sum(1 for w in ORGAN if w in c); l = sum(1 for w in LAB if w in c)
    return s, o, l
def text(el):
    return html.unescape(" ".join(("".join(el.itertext())).split())) if el is not None else ""
summary = []
for pat, q in QUERIES.items():
    arts = []; cursor = "*"
    while True:
        url = BASE + "search?" + urllib.parse.urlencode({"query": q, "format": "json", "pageSize": 100, "resultType": "core", "cursorMark": cursor})
        d = json.loads(get(url) or b"{}")
        res = d.get("resultList", {}).get("result", [])
        for r in res:
            arts.append({"pmcid": r.get("pmcid"), "doi": r.get("doi"), "title": html.unescape(r.get("title") or ""), "journal": (r.get("journalInfo") or {}).get("journal", {}).get("title"),
                         "year": r.get("pubYear"), "license": r.get("license"), "authors": r.get("authorString")})
        nxt = d.get("nextCursorMark")
        if not res or not nxt or nxt == cursor: break
        cursor = nxt; time.sleep(0.3)
    arts = [a for a in arts if a["pmcid"]]
    with open(f"{OUT}/{pat}_articles.jsonl", "w") as f:
        for a in arts: f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(pat, "articles with PMCID:", len(arts), flush=True)
    nfig = 0; ncand = 0
    with open(f"{OUT}/{pat}_figures.jsonl", "w") as f:
        for i, a in enumerate(arts):
            xml = get(BASE + a["pmcid"] + "/fullTextXML")
            if not xml: continue
            try: root = ET.fromstring(xml)
            except ET.ParseError as e: print("XML", a["pmcid"], e, flush=True); continue
            for fig in root.iter("fig"):
                label = text(fig.find("label")); cap = text(fig.find("caption"))
                hrefs = [g.get("{http://www.w3.org/1999/xlink}href") for g in fig.iter("graphic")]
                s, o, l = score(cap)
                rec = {"pat": pat, "pmcid": a["pmcid"], "doi": a["doi"], "year": a["year"], "journal": a["journal"], "label": label,
                       "caption": cap[:1500], "hrefs": hrefs, "s": s, "o": o, "l": l, "cand": int(s >= 1 and o >= 1 and l <= 2)}
                nfig += 1; ncand += rec["cand"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 50 == 0: print(pat, i, "/", len(arts), "figures:", nfig, "candidates:", ncand, flush=True)
            time.sleep(0.25)
    summary.append((pat, len(arts), nfig, ncand)); print("DONE", pat, len(arts), nfig, ncand, flush=True)
rows = []
for pat in QUERIES:
    for line in open(f"{OUT}/{pat}_figures.jsonl"):
        r = json.loads(line)
        if r["cand"]: rows.append(r)
with open(f"{OUT}/figure_candidates.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pat", "pmcid", "doi", "year", "journal", "label", "s", "o", "l", "hrefs", "caption"])
    for r in rows: w.writerow([r["pat"], r["pmcid"], r["doi"], r["year"], r["journal"], r["label"], r["s"], r["o"], r["l"], ";".join(h or "" for h in r["hrefs"]), r["caption"][:600]])
print("SUMMARY", summary, "total candidates", len(rows))
