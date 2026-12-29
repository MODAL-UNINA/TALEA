"""Advisor, knowledge base: draft integrated pest management records from the ER 2026 sheets.

Reads the tables of the "Difesa <coltura> 2026" sheets of the Emilia-Romagna integrated production guidelines
(sources/dpi_er_2026/, with manifest.csv) and writes one record for each host x disease pair
of the 6 diseases of the project (HOSTS_BY_CLASS in training/data.py).

The extraction is automatic and therefore only a DRAFT: every record starts with state "draft" and an empty
verified_by, and must be compared by hand with the indicated PDF page before it is used. Rows that pdfplumber
assigns doubtfully (e.g. a substance on the CRITTOGAME header row) are marked with "position_uncertain".

Usage (requires pdfplumber, in a separate environment):
    python advisor/extract_integrated.py
Writes advisor/base/integrated_draft.json and advisor/base/integrated_draft.md (sheet for the person who checks).
"""
import csv
import json
import os
import re
import sys

import pdfplumber

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(HERE, "sources", "dpi_er_2026")
BASE = os.path.join(HERE, "base")
YEAR = 2026

# Copy of training/data.py (HOSTS_BY_CLASS), to avoid depending on torch: if it changes there, change it here too.
PRUNUS = {"peach", "apricot", "cherry", "plum", "almond"}
HOSTS_BY_CLASS = {
    "brown_rot": PRUNUS | {"apple", "pear"},
    "leaf_curl": {"peach", "almond"},
    "scab": {"apple", "pear"},
    "sharka": PRUNUS,
    "psa": {"kiwi"},
    "brown_spot": {"pear"},
}
AGENT = {  # fixed rules per disease (C.2): type of agent; the regulatory status is to be confirmed with the Plant Health Service
    "brown_rot": "fungo (Monilinia spp.)",
    "leaf_curl": "fungo (Taphrina deformans)",
    "scab": "fungo (Venturia inaequalis / V. pirina)",
    "sharka": "virus (Plum pox virus), trasmesso da afidi",
    "psa": "batterio (Pseudomonas syringae pv. actinidiae)",
    "brown_spot": "fungo (Stemphylium vesicarium)",
}
# ER sheet used per host: the most recent version on the website (Last-Modified); the others stay in sources/ for comparison.
SHEET = {
    "peach": ("pesco", "difesa_pesco_2026_27-1.pdf"),
    "apricot": ("albicocco", "difesa_albicocco_2026.pdf"),
    "cherry": ("ciliegio", "difesa_ciliegio_2026.pdf"),
    "plum": ("susino", "difesa_susino_2026.pdf"),
    "apple": ("melo", "difesa_melo_2026.pdf"),
    "pear": ("pero", "difesa_pero_2026_26-2.pdf"),
    "kiwi": ("actinidia", "difesa_actinidia_2026.pdf"),
    "almond": ("mandorlo", None),  # no ER plant-protection sheet for almond
}
ROW = {  # how the disease block is recognised in the PESTS' column
    "brown_rot": r"^Monilia\b",
    "leaf_curl": r"^Bolla\b",
    "scab": r"^Ticchiolatura\b",
    "sharka": r"^Sharka\b",
    "psa": r"PSA|actinidiae",
    "brown_spot": r"^Maculatura bruna\b",
}
CATEGORIES = {"CRITTOGAME", "BATTERIOSI", "VIROSI", "FITOFAGI", "FITOFAGI PRINCIPALI", "FITOFAGI OCCASIONALI"}
LEGEND = {
    "n_max_sa": "(1) numero massimo di interventi all'anno per singola s.a. o sottogruppo, indipendentemente dall'avversita'",
    "n_max_group": "(2) numero massimo di interventi per gruppo di s.a., indipendentemente dall'avversita'",
}


def cleanup(s):
    return re.sub(r"\s+", " ", (s or "").replace("\n", " ")).strip()


def rows_table(pdf_path):
    """All the table rows, page by page, normalised to 6 columns:
    pest or disease, criteria, active substance, (1), (2), notes. Skips repeated headers."""
    out = []
    with pdfplumber.open(pdf_path) as pdf:
        for npag, page in enumerate(pdf.pages, 1):
            for t in page.extract_tables():
                for r in t:
                    r = [cleanup(c) for c in r]
                    if r and r[0].startswith("AVVERSIT"):
                        continue
                    if len(r) == 6:
                        av, cr, sa, n1, n2, note = r
                        if not n1 and not n2:  # apple: active substance and numbers in the same cell ("Captano 4"), empty columns
                            m = re.match(r"^(.*?)\s+(\d+\*{0,2}|\(\*+\))(?:\s+(\d+\*{0,2}))?$", sa)
                            if m:
                                sa, n1, n2 = m.group(1), m.group(2), m.group(3) or ""
                    else:
                        r = (r + [""] * 6)[:6]
                        av, cr, sa, n1, n2, note = r
                    out.append(dict(page=npag, pests=av, criteria=cr, sa=sa, n1=n1, n2=n2, note=note))
    return out


def blocks(rows):
    """Groups the rows by pest or disease. A row with the name in column 1 (initial capital, not in brackets)
    opens a block; brackets and lower-case continuations are appended to the name; rows empty in column 1 (also
    on a new page) continue the current block."""
    out, cur, category, orphan = [], None, None, []
    for r in rows:
        av = r["pests"]
        if av in CATEGORIES:
            category = av
            if r["sa"] or r["criteria"]:
                orphan.append(r)  # header row with content: assigned to the next block, marked
            continue
        new = av and not av.startswith("(") and av[0].isupper() and not (cur and cur["_opened_brackets"])
        if new:
            cur = dict(name=av, category=category, pages=[r["page"]], rows=[], _opened_brackets=av.count("(") > av.count(")"))
            for o in orphan:
                cur["rows"].append({**o, "position_uncertain": True})
            orphan = []
            out.append(cur)
        elif av and cur:
            cur["name"] += " " + av
            cur["_opened_brackets"] = cur["name"].count("(") > cur["name"].count(")")
        if cur is None:
            continue
        if r["page"] not in cur["pages"]:
            cur["pages"].append(r["page"])
        cur["rows"].append(r)
    for b in out:
        b.pop("_opened_brackets", None)
    return out


def record(host, disease, block, crop, file, url):
    criteria, substances, note = [], [], []
    for r in block["rows"]:
        if r["criteria"]:
            criteria.append(r["criteria"])
        if r["note"]:
            note.append(r["note"])
        if r["sa"].startswith(("Al massimo", "Ammess", "Si ")):  # note that ended up in the active substance column
            note.append(r["sa"])
            r = {**r, "sa": ""}
        if r["sa"]:
            prev = substances[-1] if substances else None
            # name over several rows: mixture "(A +" / "B)", or "Estratto acquoso di" / "Lupinus albus dolce"
            if prev and (prev["name"].count("(") > prev["name"].count(")") or re.search(r"\b(di|del|della|e)$", prev["name"])):
                prev["name"] += " " + r["sa"]
                prev["n_max_sa"] = prev["n_max_sa"] or r["n1"] or None
                prev["n_max_group"] = prev["n_max_group"] or r["n2"] or None
                continue
            s = dict(name=r["sa"], n_max_sa=r["n1"] or None, n_max_group=r["n2"] or None)
            if r.get("position_uncertain"):
                s["position_uncertain"] = True
            substances.append(s)
    return dict(
        id=f"dpi-er-{YEAR}-{crop}-{disease}",
        host=host, crop=crop, disease=disease, regime="integrato", agent=AGENT[disease],
        pest_in_sheet=block["name"], category=block["category"],
        treatment_criteria=" ".join(criteria), active_substances=substances, restrictions_and_notes=note,
        source=dict(title=f"Disciplinari di produzione integrata Emilia-Romagna {YEAR}, Difesa integrata {crop}",
                   file=file, url=url, year=YEAR, pages=block["pages"]),
        column_legend=LEGEND, status="draft", verified_by=None,
    )


def main():
    manifest = {r["file"]: r for r in csv.DictReader(open(os.path.join(SOURCES, "manifest.csv")))}
    cache, records, missing = {}, [], []
    for disease, hosts in HOSTS_BY_CLASS.items():
        for host in sorted(hosts):
            crop, file = SHEET[host]
            if file is None:
                missing.append(dict(host=host, crop=crop, disease=disease,
                                     reason="nessuna scheda di difesa ER per questa coltura"))
                continue
            if file not in cache:
                cache[file] = blocks(rows_table(os.path.join(SOURCES, file)))
            found = [b for b in cache[file] if re.search(ROW[disease], b["name"])]
            if not found:
                missing.append(dict(host=host, crop=crop, disease=disease,
                                     reason=f"la scheda {file} non ha una riga per questa patologia"))
                continue
            if len(found) > 1:
                sys.exit(f"{file}: {len(found)} blocks for {disease}: {[b['name'] for b in found]}")
            records.append(record(host, disease, found[0], crop, file, manifest[file]["url"]))

    os.makedirs(BASE, exist_ok=True)
    meta = dict(script="advisor/extract_integrated.py",
                note="BOZZA estratta automaticamente: ogni record va verificato sul PDF prima dell'uso.")
    json.dump(dict(meta=meta, record=records, pairs_without_record=missing),
              open(os.path.join(BASE, "integrated_draft.json"), "w"), ensure_ascii=False, indent=1)

    md = ["# Knowledge base C.2, integrated regime: draft to be checked", "",
          "Extracted automatically from the ER 2026 plant-protection sheets with `advisor/extract_integrated.py`. For each",
          "record: compare with the indicated PDF page, correct the JSON, then set `status: verified`",
          "and `verified_by`. The substances marked *uncertain position* were on a header",
          "row: check which pest or disease they belong to.", "",
          "Typical extraction errors to check: numbers (1) and (2) shifted by one column (for apple the two",
          "columns are merged in the PDF), note asterisks not linked to the right substance, substances on two rows.", "",
          f"Host x disease pairs: {len(records) + len(missing)}; with a record: {len(records)}; without: {len(missing)}.", ""]
    for r in records:
        md += [f"## {r['crop']} x {r['disease']}  (`{r['id']}`)", "",
               f"- Source: {r['source']['file']}, pages {', '.join(map(str, r['source']['pages']))}",
               f"- In the sheet: {r['pest_in_sheet']} ({r['category']})",
               f"- Intervention criteria: {r['treatment_criteria'] or '(none)'}", "",
               "| Active substance or beneficial organism | (1) | (2) | |", "|---|---|---|---|"]
        md += [f"| {s['name']} | {s['n_max_sa'] or ''} | {s['n_max_group'] or ''} | "
               f"{'uncertain position' if s.get('position_uncertain') else ''} |" for s in r["active_substances"]]
        md += ["", "Limitations and notes: " + (" / ".join(r["restrictions_and_notes"]) or "(none)"), "",
               "- [ ] verified (name, date):", ""]
    md += ["## Pairs without a record", "", "| Host | Disease | Reason |", "|---|---|---|"]
    md += [f"| {m['crop']} | {m['disease']} | {m['reason']} |" for m in missing]
    open(os.path.join(BASE, "integrated_draft.md"), "w").write("\n".join(md) + "\n")

    for r in records:
        print(f"{r['crop']:10s} {r['disease']:17s} p.{r['source']['pages']}  {len(r['active_substances'])} s.a.  "
              f"[{r['pest_in_sheet'][:60]}]")
    for m in missing:
        print(f"{m['crop']:10s} {m['disease']:17s} -- {m['reason']}")
    print(f"written {BASE}/integrated_draft.json and .md")


if __name__ == "__main__":
    main()
