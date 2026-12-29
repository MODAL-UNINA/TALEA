"""Advisor: lists the pests and diseases (fungal, bacterial and viral diseases) of the ER 2026 sheets and writes
those outside the 6 diseases of the system to base/sheet_pests.json. generate.py uses it to recognise, in follow-up
questions, a disease that the system does not cover. The list comes from the sheets, not from the scenarios.

Usage (requires pdfplumber, in a separate environment):
    python advisor/list_pests.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_integrated as E  # noqa: E402

# sheet rows that correspond to the 6 diseases of the system
SYSTEM_TERMS = ("bolla del pesco", "monilia", "sharka", "ticchiolatura", "maculatura bruna", "batteriosi")
# common synonyms that appear in the scientific name of the row (apple powdery mildew, "mal bianco": "Oidium farinosum")
SYNONYMS = {"oidio": "mal bianco"}


def main():
    rows = {}
    for f in sorted(os.listdir(E.SOURCES)):
        if f.endswith(".pdf"):
            for b in E.blocks(E.rows_table(os.path.join(E.SOURCES, f))):
                if b["category"] in ("CRITTOGAME", "BATTERIOSI", "VIROSI"):
                    rows.setdefault(b["name"], set()).add(f.split("_")[1])
    names = set()
    for n in rows:
        common = re.sub(r"\s+e$", "", n.split("(")[0].strip().lower())
        if common and not common.startswith(SYSTEM_TERMS):
            names.add(common)
    out = dict(source="schede di difesa integrata ER 2026 in sources/dpi_er_2026/ (crittogame, batteriosi, virosi)",
               rows_sheets={k: sorted(v) for k, v in sorted(rows.items())},
               outside_system=sorted(names), synonyms=SYNONYMS)
    json.dump(out, open(os.path.join(HERE, "base", "sheet_pests.json"), "w"), indent=1, ensure_ascii=False)
    print(f"{len(rows)} rows in the sheets, {len(names)} names outside the 6: {sorted(names)}")


if __name__ == "__main__":
    main()
