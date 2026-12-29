"""Lexicon of active substances for the C.5 checks.

The "no substance outside the record" check needs to recognise names of active substances in the text of an answer.
The lexicon collects:
- all the substances of ALL the rows of the ER sheets used (not only the 6 diseases: also insecticides, acaricides...);
- the entries of Annex I of Reg. (EU) 2021/1165;
- a hand-written list of substances common in fruit growing but absent from the sheets (revoked or not provided for),
  because an LLM may name them anyway.
Each name is reduced to simple terms: mixtures "(A + B)" become A and B, asterisks and notes are removed.
The aliases of copper are collected under a single canonical term ("rame").

Usage (requires pdfplumber, in a separate environment):
    python advisor/build_lexicon.py
Writes advisor/base/substance_lexicon.json.
"""
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_integrated import SOURCES, SHEET, rows_table  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "base")
ANNEX = os.path.join(HERE, "sources", "reg_eu_2021_1165", "annex_I.csv")

# Substances not in the ER 2026 sheets that a model might cite (revoked in the EU or not provided for in ER).
EXTRA = ["mancozeb", "metiram", "propineb", "thiram", "ziram", "folpet", "iprodione", "carbendazim", "tiofanate-metile",
         "clorpirifos", "clorpirifos-metile", "dimetoato", "imidacloprid", "thiamethoxam", "clothianidin",
         "fosmet", "metomil", "cyproconazolo", "flusilazolo", "miclobutanil", "fenbuconazolo", "bitertanolo",
         "triadimenol", "procimidone", "vinclozolin", "clorotalonil", "streptomicina", "kasugamicina",
         "glifosate", "diquat", "paraquat"]

# canonical term -> variants that denote it in the text
ALIAS = {
    "rame": ["rame", "rameici", "rameico", "rameica", "prodotti rameici", "idrossido di rame", "ossicloruro di rame",
             "ossido di rame", "ossido rameoso", "solfato di rame", "poltiglia bordolese", "solfato tribasico di rame"],
    "bicarbonato di potassio": ["bicarbonato di potassio", "idrogenocarbonato di potassio"],
    "bicarbonato di sodio": ["bicarbonato di sodio", "idrogenocarbonato di sodio"],
    "polisolfuro di calcio": ["polisolfuro di calcio", "zolfo calcico"],
    "olio di arancio": ["olio di arancio", "olio essenziale di arancio dolce", "olio essenziale arancio dolce"],
    "olio minerale": ["olio minerale", "oli minerali", "olio di paraffina", "oli di paraffina"],
    # different spellings of the same substance in the ER sheets
    "laminarina": ["laminarina", "laminarin"],
    "dithianon": ["dithianon", "ditianon"],
    "difenoconazolo": ["difenoconazolo", "difenconazolo"],
    "ciprodinil": ["ciprodinil", "cyprodinil"],
    "penthiopyrad": ["penthiopyrad", "penthiopirad"],
    "trifloxystrobin": ["trifloxystrobin", "tryfloxistrobin"],
    "eugenolo": ["eugenolo", "eugeniolo"],
    "lambda-cialotrina": ["lambda-cialotrina", "lambdacialotrina", "lamba-cialotrina", "lambadacialotrina"],
    "fosfonato di potassio": ["fosfonato di potassio", "fosfonato di k"],
    "saccharomyces cerevisiae": ["saccharomyces cerevisiae", "saccaromyces cerevisiae"],
    "cyflufenamid": ["cyflufenamid", "cyflufenamide"],
    "fenpyroximate": ["fenpyroximate", "fenpiroximate", "fenpiroxamate"],
    "pyriproxyfen": ["pyriproxyfen", "pyriproxifen", "pyryproxyfen"],
    "flupyradifurone": ["flupyradifurone", "flupiradifurone"],
    "tebufenpyrad": ["tebufenpyrad", "tebufenpirad"],
    "cyflumetofen": ["cyflumetofen", "ciflumetofen"],
    "tau-fluvalinate": ["tau-fluvalinate", "tau fluvalinate"],
}
DISCARD = re.compile(r"^(e|o|di|a base di|prodotti|sostanze attive.*|al massimo.*|ammess.*|si .*|tra .*|\W*)$", re.I)
# note sentences that ended up in the substance column, or truncated names: not substances
NOT_SUBSTANCE = re.compile(r"contro|intervent|ammess|esclusione|localizzare|confusione|distrazione|trappol|attract|"
                          r"ulteriore|riportate|\b(di|con|e)$|^arancio dolce$|^equisetum|^lupinus albus dolce$", re.I)


def terms(name):
    """'(Tebuconazolo + Trifloxystrobin)*' -> ['tebuconazolo', 'trifloxystrobin']"""
    name = re.sub(r"\(\*+\)|\*+|\b\d+\b", " ", name)
    out = []
    for part in re.split(r"\+|,|;| e (?=[A-Z])", name):
        t = re.sub(r"[()\[\]]", " ", part)
        t = re.sub(r"\s+", " ", t).strip(" .-").lower()
        if len(t) >= 4 and not DISCARD.match(t) and not NOT_SUBSTANCE.search(t):
            out.append(t)
    return out


def main():
    terms_source = {}
    for crop, file in SHEET.values():
        if not file:
            continue
        for r in rows_table(os.path.join(SOURCES, file)):
            for t in terms(r["sa"]):
                terms_source.setdefault(t, set()).add(f"scheda ER {crop}")
    for v in csv.DictReader(open(ANNEX)):
        for t in terms(v["entry"]):
            terms_source.setdefault(t, set()).add("allegato I Reg. 2021/1165")
    for t in EXTRA:
        terms_source.setdefault(t, set()).add("elenco a mano (fuori schede)")

    canonical = {}
    for can, variants in ALIAS.items():
        for v in variants:
            canonical[v] = can
    # terms that contain an alias (e.g. "prodotti rameici") map to the canonical term
    base_alias = list(canonical.items())
    for t in list(terms_source):
        for v, can in base_alias:
            if t == v or re.search(rf"\b{re.escape(v)}\b", t):
                canonical.setdefault(t, can)
    lexicon = dict(
        note="generato da advisor/build_lexicon.py; i termini sono minuscoli; alias -> termine canonico",
        terms={t: sorted(f) for t, f in sorted(terms_source.items())},
        alias=canonical,
    )
    os.makedirs(BASE, exist_ok=True)
    json.dump(lexicon, open(os.path.join(BASE, "substance_lexicon.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{len(terms_source)} terms, {len(canonical)} aliases -> {BASE}/substance_lexicon.json")


if __name__ == "__main__":
    main()
