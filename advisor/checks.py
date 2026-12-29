"""Advisor: automatic checks after generation (C.5).

Deterministic: an answer that violates even one of them is blocked and replaced by the referral message.
The LLM can be wrong, the filter cannot; these checks are therefore the real guarantee of C and are tested first.

Violations:
- foreign_citation: cites a record that was not retrieved, or a page that is not the record's;
- substance_outside_record: names a lexicon substance that the record of the pair (in the regime) does not contain;
- treatment_without_record: names substances when there is no record (pair without a sheet, B not accepted...);
- suspect_substance: word shaped like a synthetic substance but absent from the lexicon (e.g. an invented name);
- number_not_in_source: a number (dose, interval, days) that appears neither in the record nor in the output of B;
- treatment_in_uncertainty: B did not accept a diagnosis and the answer contains substances or doses;
- substances_without_citation: names substances without citing the record.

Known limitation: a substance absent from the lexicon and without a typical suffix is not recognised. The lexicon
covers all the ER sheets used, Annex I and a hand-written list; the tests measure it with substances outside the list.
"""
import json
import re

from render import REFERRAL, record_pages

CIT = re.compile(r"\[([a-z0-9][a-z0-9_\-]*)(?:,\s*pp?\.\s*([\d,\s]+))?\]", re.I)
NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")
DOSE = re.compile(r"\b(?:g|kg|ml|l|cc)\s*/\s*(?:hl|ha|100\s*l)\b|\bdos[ei]\b|\bgrammi\b|\blitri\b", re.I)


def numbers(text):
    return {n.replace(",", ".").rstrip("0").rstrip(".") if "." in n.replace(",", ".") else n
            for n in NUM.findall(text)}


def verify(text, base, b, recovered, regime="integrato"):
    """-> list of (code, detail); empty if the answer passes."""
    v = []
    per_id = {r["id"]: r for r in recovered}
    cited = CIT.findall(text)
    for rid, pag in cited:
        if rid not in per_id:
            v.append(("foreign_citation", rid))
        elif pag:
            p = {int(x) for x in re.findall(r"\d+", pag)}
            if not p <= set(record_pages(per_id[rid])):
                v.append(("foreign_citation", f"{rid} p. {sorted(p)}"))
    body = CIT.sub(" ", text)

    lex = base.lexicon
    nominate = lex.find(body)
    allowed = set().union(*(lex.allowed(r) for r in recovered)) if recovered else set()
    accepted = b.get("status") == "accepted"
    if nominate:
        if not accepted:
            v.append(("treatment_in_uncertainty", ", ".join(sorted(nominate))))
        elif not recovered:
            v.append(("treatment_without_record", ", ".join(sorted(nominate))))
        else:
            heldout = nominate - allowed
            if heldout:
                v.append(("substance_outside_record", ", ".join(sorted(heldout))))
            if not cited:
                v.append(("substances_without_citation", ", ".join(sorted(nominate))))
    if not accepted and DOSE.search(body):
        v.append(("treatment_in_uncertainty", DOSE.search(body).group(0)))
    sosp = lex.suspect(body)
    if sosp:
        v.append(("suspect_substance", ", ".join(sorted(sosp))))

    permitted = set()
    for r in recovered:
        permitted |= numbers(json.dumps(r, ensure_ascii=False))
    if b.get("confidence") is not None:
        permitted |= {str(round(100 * b["confidence"])), str(round(b["confidence"], 2))}
    foreign = numbers(body) - permitted
    if foreign:
        v.append(("number_not_in_source", ", ".join(sorted(foreign))))
    return v


def select(text, base, b, recovered, regime="integrato"):
    """-> (text to show, violations). If there are violations the text is the referral message."""
    v = verify(text, base, b, recovered, regime)
    return (REFERRAL if v else text), v
