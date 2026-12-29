"""Advisor: access to the C.2 knowledge base and retrieval by key (C.3).

Retrieval is not by similarity: (host, disease, regime) -> the exact record, or None. No vector search for the
plant-protection part. By default only the hand-checked records are used; tests can also use the unverified records
with only_verified=False (and state so in the results).

Standard library only.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "base")
FILE_REGIME = {"integrato": "integrated.json", "biologico": "organic.json"}

# copy of training/data.py (HOSTS_BY_CLASS) and Italian names for the answers
PRUNUS = {"peach", "apricot", "cherry", "plum", "almond"}
HOSTS_BY_CLASS = {
    "brown_rot": PRUNUS | {"apple", "pear"},
    "leaf_curl": {"peach", "almond"},
    "scab": {"apple", "pear"},
    "sharka": PRUNUS,
    "psa": {"kiwi"},
    "brown_spot": {"pear"},
}
CROP = {"peach": "pesco", "apricot": "albicocco", "cherry": "ciliegio", "plum": "susino", "almond": "mandorlo",
           "apple": "melo", "pear": "pero", "kiwi": "actinidia"}
NAME_CLASS = {"healthy": "pianta sana", "brown_rot": "monilia", "leaf_curl": "bolla del pesco",
               "scab": "ticchiolatura", "sharka": "sharka (vaiolatura delle drupacee)",
               "psa": "cancro batterico dell'actinidia (PSA)", "brown_spot": "maculatura bruna del pero"}


class Base:
    def __init__(self, only_verified=True):
        self.only_verified = only_verified
        self.record, self.without_record = {}, {}
        for regime, file in FILE_REGIME.items():
            d = json.load(open(os.path.join(BASE, file)))
            for r in d["record"]:
                if only_verified and r.get("status") != "verified":
                    continue
                self.record[(r["host"], r["disease"], regime)] = r
            for m in d["pairs_without_record"]:
                self.without_record[(m["host"], m["disease"])] = m["reason"]
        self.lexicon = Lexicon()

    def retrieve(self, host, disease, regime="integrato"):
        """The record of the pair, or None (pair without a sheet, unverified record, disease not in the list)."""
        return self.record.get((host, disease, regime))

    def per_id(self, rid):
        for r in self.record.values():
            if r["id"] == rid:
                return r
        return None


class Lexicon:
    """Recognises names of active substances in a text and reduces them to canonical terms."""

    # chemical names that are not in the lexicon but are shaped like a synthetic active substance
    # (suffixes chosen so as not to hit common Italian words: no -ina, -ide, clor-)
    SUFFIXES = re.compile(r"\b[a-z]{3,}(?:azolo|azole|strobin|carb|carbe|fos|thrin|zeb|mid|nil|oxam|"
                          r"fenone|pyrad|xyfen|toato|-metile)\b", re.I)

    def __init__(self):
        d = json.load(open(os.path.join(BASE, "substance_lexicon.json")))
        self.alias = d["alias"]
        terms = set(d["terms"]) | set(self.alias)
        # from longest to shortest, so that "rame" inside "ossicloruro di rame" is not counted as a separate term
        self.terms = sorted(terms, key=len, reverse=True)
        self._re = re.compile(r"(?<![\w-])(" + "|".join(re.escape(t) for t in self.terms) + r")(?![\w-])", re.I)

    def canonical(self, t):
        t = t.lower()
        return self.alias.get(t, t)

    def find(self, text):
        """Canonical terms of the substances named in the text."""
        return {self.canonical(m.group(1)) for m in self._re.finditer(text)}

    def suspect(self, text):
        """Words shaped like a synthetic substance but absent from the lexicon (e.g. 'mancozeb' if it were missing)."""
        known = {m.group(1).lower() for m in self._re.finditer(text)}
        words = {m.group(0).lower() for m in self.SUFFIXES.finditer(text)}
        return {p for p in words if not any(p in n for n in known)}

    def allowed(self, record):
        """Canonical terms of the substances that the record allows to be named."""
        if record is None:
            return set()
        names = record.get("active_substances") or record.get("allowed_substances") or []
        return self.find(" ; ".join(s["name"] for s in names))
