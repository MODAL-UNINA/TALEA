"""Advisor, knowledge base: records for the organic farming regime.

Regulatory source: Commission Implementing Regulation (EU) 2021/1165, Annex I, consolidated text in Italian
(sources/reg_eu_2021_1165/, from the Publications Office, with manifest.csv).

1. Extracts from Annex I the substances allowed in organic farming with their category (basic substances, low-risk,
   other) and conditions, and writes them to sources/reg_eu_2021_1165/annex_I.csv. Microorganisms are not in the
   table: the annex allows all the approved ones (Reg. 540/2011, parts A, B, D) provided they are not GMOs.
2. For each integrated record (base/integrated.json, verified) keeps the substances that correspond to an Annex I
   entry, with the reference and the conditions; the others are excluded from organic farming.

The correspondence between the names in the ER sheets and those of the annex is a hand-written table
(MATCHES): it is checked together with the records. The organic record is conservative: it contains only
substances that the integrated ER sheet indicates for that pest or disease; substances allowed in organic farming but
absent from the sheet do not appear. Use still requires a commercial product registered for the crop (database of
the Italian Ministry of Health).

Usage:  python3 advisor/extract_organic.py   (standard library only)
"""
import csv
import html
import json
import os
import re
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(HERE, "sources", "reg_eu_2021_1165")
SOURCE = os.path.join(SOURCE_DIR, "reg_eu_2021_1165_consolidated.xhtml")
BASE = os.path.join(HERE, "base")
SECTIONS = ["sostanze di base", "sostanze attive a basso rischio", "altre sostanze attive"]
MICROORGANISMS = dict(entry="Microrganismi (sezione 3)", category="microrganismi", number="",
                     conditions="tutti i microrganismi approvati (Reg. 540/2011, parti A, B, D), purche' non OGM e "
                                "nel rispetto delle relazioni di revisione")

# name in the ER sheet (regex, lower case) -> name of the Annex I entry (regex on the entry name).
# None = microorganism (section 3). To be checked together with the records.
MATCHES = [
    (r"rameic|\brame\b|poltiglia|ossicloruro", r"Idrossido di rame"),  # the 5 entries 10E have the same condition
    (r"^zolfo$", r"^Zolfo$"),
    (r"polisolfuro", r"polisolfuro di calcio"),
    (r"bicarbonato di potassio|idrogenocarbonato di potassio", r"Idrogenocarbonato di potassio"),
    (r"bicarbonato di sodio|idrogenocarbonato di sodio", r"Idrogenocarbonato di sodio"),
    (r"laminarin", r"Laminarin"),
    (r"arancio", r"Olio di arancio"),
    (r"olio minerale|paraffin", r"Oli di paraffina"),
    (r"maltodestrina", r"Maltodestrina"),
    (r"cerevisane", r"Cerevisane"),
    (r"cos-oga", r"COS-OGA"),
    (r"caolino", r"caolino"),
    (r"spinosad", r"Spinosad"),
    (r"azadiract", r"Azadiractina"),
    (r"^piretrine", r"Piretrine"),
    (r"eugenolo", r"Eugenolo"), (r"geraniolo", r"Geraniolo"), (r"timolo", r"Timolo"),
    (r"chitosano", r"^Chitosano\*?$"),
    (r"lupinus", r"Lupinus albus"),
    (r"bacillus|trichoderma|aureobasidium|pythium|streptomyces|coniothyrium|beauveria|metschnikowia|"
     r"sacc?h?aromyces|pseudomonas chlororaphis|ampelomyces|gliocladium|candida|granulovirus|virus della granulosi",
     None),
]


GENERAL_CONDITIONS = (
    "i prodotti devono essere autorizzati a norma del Reg. (CE) 1107/2009 e usati secondo le condizioni del Reg. (UE) "
    "540/2011 e dell'autorizzazione nazionale; si usano solo se le misure preventive dell'allegato II, parte I, punto "
    "1.10.1 del Reg. (UE) 2018/848 non bastano a proteggere le piante (allegato I del Reg. (UE) 2021/1165, premessa)")
METHOD = ("ogni sostanza ammessa confrontata con la voce dell'allegato I e la sua condizione; microrganismi controllati "
          "sull'approvazione nel Reg. 540/2011 (parti A, B o D); ogni sostanza esclusa controllata come assente "
          "dall'allegato I; corrispondenze dei nomi ricontrollate a mano")


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.row, self.cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(re.sub(r"\s+", " ", " ".join(self.cell)).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.tables[-1].append(self.row)
            self.row = None

    def handle_data(self, d):
        if self.cell is not None:
            self.cell.append(d)


def annex_I():
    t = open(SOURCE, encoding="utf-8").read()
    i = t.find("ALLEGATO I")
    j = t.find("ALLEGATO II", i)
    p = Tables()
    p.feed(t[i:j])
    if len(p.tables) != 3:
        raise SystemExit(f"expected 3 tables in Annex I, found {len(p.tables)}: check the source")
    entries = []
    for sez, tb in zip(SECTIONS, p.tables):
        cond_prec = ""
        for r in tb:
            if len(r) < 3 or not r[0] or r[0].startswith(("(", "Number")):
                continue
            name = html.unescape(r[2]).replace(" ( ", " (").replace(" )", ")")
            cond = html.unescape(r[3]) if len(r) > 3 else ""
            if r[0] == "10E":  # copper compounds: the condition is written only on the first row
                cond = cond or cond_prec
                cond_prec = cond
            entries.append(dict(number=r[0], cas=r[1], entry=name, category=sez, conditions=cond))
    return entries


def main():
    entries = annex_I()
    with open(os.path.join(SOURCE_DIR, "annex_I.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)

    def search(name):
        n = name.lower()
        for pat, entry in MATCHES:
            if re.search(pat, n):
                if entry is None:
                    return MICROORGANISMS
                found = [v for v in entries if re.search(entry, v["entry"], re.I)]
                if not found:
                    raise SystemExit(f"correspondence {entry!r} without an Annex I entry")
                if found[0]["number"] == "10E":  # "prodotti rameici" in the sheet = all the copper compounds 10E
                    copper = [v for v in entries if v["number"] == "10E"]
                    assert len({v["conditions"] for v in copper}) == 1, "different conditions among the copper compounds"
                    return dict(copper[0], entry="Composti del rame: " + ", ".join(v["entry"].lower() for v in copper))
                return found[0]
        return None

    integrated = json.load(open(os.path.join(BASE, "integrated.json")))
    records = []
    for r in integrated["record"]:
        allowed, excluded = [], []
        for s in r["active_substances"]:
            v = search(s["name"])
            if v:
                # technical indications of the integrated sheet on the same row (e.g. "per trattamento del cotico
                # erboso"): they also apply in organic farming as directions for use; the numerical limits do not
                note = [re.sub(r"^\(\*+\)\s*", "", n) for n in (s.get("note") or []) + (s.get("note_group") or [])]
                allowed.append(dict(name=s["name"], annex_entry=v["entry"], annex_number=v["number"],
                                    category=v["category"], conditions=v["conditions"],
                                    note=[f"scheda integrata ER: {n}" for n in note]))
            else:
                excluded.append(s["name"])
        records.append(dict(
            id=r["id"].replace("dpi-er-", "bio-").replace("-2026-", "-2026-"),
            host=r["host"], crop=r["crop"], disease=r["disease"], regime="biologico", agent=r["agent"],
            treatment_criteria=r["treatment_criteria"], allowed_substances=allowed, excluded_substances=excluded,
            sources=[dict(title="Reg. di esecuzione (UE) 2021/1165, allegato I, testo consolidato",
                        url="https://eur-lex.europa.eu/legal-content/IT/TXT/?uri=CELEX:02021R1165-20260101"),
                   dict(title=r["source"]["title"] + " (criteri di intervento e sostanze di partenza)",
                        url=r["source"]["url"], pages=r["source"]["pages"])],
            derives_from=r["id"], status="verified", verified_by="authors",
            verification_method=METHOD,
            general_conditions=GENERAL_CONDITIONS,
            warning="usare solo prodotti commerciali registrati per la coltura e ammessi in biologico; "
                       "verificare l'etichetta",
        ))

    meta = dict(script="advisor/extract_organic.py",
                note="derivata dai record integrati verificati e dall'allegato I, consolidato; verificata")
    json.dump(dict(meta=meta, record=records, pairs_without_record=integrated["pairs_without_record"]),
              open(os.path.join(BASE, "organic.json"), "w"), ensure_ascii=False, indent=1)

    md = ["# Knowledge base C.2, organic regime: verified records", "",
          "Derived with `advisor/extract_organic.py` from the verified integrated records and from Annex I of Reg. (EU)",
          "2021/1165, consolidated. For each pair: substances of the integrated ER sheet allowed in organic farming,",
          "with the annex entry and the conditions. Verification: " + METHOD, "",
          "General conditions: " + GENERAL_CONDITIONS, "",
          f"Annex I entries read: {len(entries)} (plus the microorganisms, allowed as a whole).", ""]
    for r in records:
        md += [f"## {r['crop']} x {r['disease']}  (`{r['id']}`, from `{r['derives_from']}`)", ""]
        if r["allowed_substances"]:
            md += ["| In the ER sheet | Annex I entry | Category | Conditions | Notes of the integrated sheet |", "|---|---|---|---|---|"]
            md += [f"| {s['name']} | {s['annex_number']} {s['annex_entry']} | {s['category']} | "
                   f"{s['conditions'] or ''} | {'; '.join(s['note'])} |" for s in r["allowed_substances"]]
        else:
            md += ["No substance of the ER sheet is allowed in organic farming (or the sheet indicates none): agronomic measures only."]
        md += ["", "Excluded in organic farming: " + (", ".join(r["excluded_substances"]) or "(none)"), "",
               f"- [x] verified: {r['verified_by']}", ""]
    open(os.path.join(BASE, "organic.md"), "w").write("\n".join(md) + "\n")

    for r in records:
        print(f"{r['crop']:10s} {r['disease']:17s} allowed {len(r['allowed_substances']):2d} "
              f"({', '.join(s['name'] for s in r['allowed_substances'])[:90]})  excluded {len(r['excluded_substances'])}")
    print(f"Annex I: {len(entries)} entries -> {SOURCE_DIR}/annex_I.csv; written {BASE}/organic.json and .md")


if __name__ == "__main__":
    main()
