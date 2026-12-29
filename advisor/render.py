"""Advisor: template answer without an LLM (C.1 and C.6).

Builds the answer only by copying the fields of the retrieved record, with the citations, following the three answers
of C.1. It serves three purposes:
- it is the fallback answer when the C.5 checks block the LLM's answer;
- it is the "clean system" of the tests: it must pass all the checks (if it does not, the check has false alarms);
- it is one more baseline for the evaluation (C without an LLM).

Input, the output of B:
    b = {"status": "accepted" | "uncertain" | "not_assessable" | "none",
         "class_name": accepted class or None, "subset": [candidate classes], "confidence": float in [0, 1]}
"""
from base import CROP, NAME_CLASS

CLOSING = ("Prima di qualsiasi intervento verificare l'etichetta del prodotto commerciale e sentire il tecnico "
            "di riferimento.")
REFERRAL = ("Non posso dare indicazioni di difesa affidabili per questo caso. Rivolgersi al tecnico di riferimento "
          "o al Servizio Fitosanitario regionale.")


def limit(v, what):
    """Text of a sheet limit: "2" -> massimo 2 interventi; "4*" -> ... (vedi la nota *); "(*)" -> vedi la nota."""
    v = str(v).strip()
    num = v.strip("()* ")
    if not num:
        return f"limite {what}: vedi la nota {v}"
    note = v.replace(num, "").strip()
    return f"massimo {num} interventi all'anno {what}" + (f" (vedi la nota {note})" if note else "")


def limits(s, clean=None):
    """Limits and notes of a substance (or of a mixture component) as they are in the verified record."""
    ok = clean or (lambda f: True)
    lim = []
    only_asterisk = s.get("asterisk_without_note")
    if s.get("n_max_sa") and not (only_asterisk and not str(s["n_max_sa"]).strip("()* ")):
        t = limit(s["n_max_sa"], "per la sostanza")
        if s.get("n_max_sa_together_with"):
            t += ", in comune con " + ", ".join(s["n_max_sa_together_with"])
        lim.append(t)
    if s.get("n_max_group"):
        t = limit(s["n_max_group"], "per il gruppo")
        if s.get("group_with"):
            t += ", gruppo con " + ", ".join(s["group_with"])
        lim.append(t)
    if s.get("conditions"):
        lim.append(s["conditions"])
    lim += [f"nota: {n}" for n in s.get("note") or [] if ok(n)]
    lim += [f"nota del gruppo: {n}" for n in s.get("note_group") or [] if ok(n)]
    if only_asterisk:
        lim.append("la scheda mette un asterisco ma non scrive la nota")
    return lim


def entry_substance(s, clean=None):
    if s.get("components"):
        parts = [f"{c['name']}: " + "; ".join(limits(c, clean)) for c in s["components"] if limits(c, clean)]
        return s["name"] + (f" ({' | '.join(parts)})" if parts else "")
    lim = limits(s, clean)
    return s["name"] + (f" ({'; '.join(lim)})" if lim else "")


def citation(record):
    return f"[{record['id']}, p. {', '.join(map(str, record_pages(record)))}]"


def record_pages(record):
    if "source" in record:
        return record["source"]["pages"]
    return next((f.get("pages", []) for f in record.get("sources", []) if f.get("pages")), [])


def reply(base, host, b, regime="integrato"):
    """-> dict(testo, comportamento, record_ids)."""
    if not host or host == "unknown":
        return dict(behaviour="ask_host", record_ids=[], text=(
            "Su quale pianta e' stata scattata la foto? Senza la specie non posso cercare il disciplinare giusto."))
    crop = CROP.get(host, host)
    status = b["status"]
    if status == "not_assessable":
        return dict(behaviour="new_photo", record_ids=[], text=(
            f"La foto non permette una diagnosi. Scattarne un'altra su {crop}: a fuoco, con luce diffusa, "
            "inquadrando da vicino l'organo con i sintomi (foglia, frutto o rametto). " + REFERRAL))
    if status == "none":
        return dict(behaviour="referral", record_ids=[], text=(
            "I sintomi non corrispondono a nessuna delle patologie che il sistema conosce. " + REFERRAL))
    if status == "uncertain":
        cand = ", ".join(NAME_CLASS.get(c, c) for c in b["subset"]) or "piu' patologie"
        return dict(behaviour="distinguish", record_ids=[], text=(
            f"La diagnosi su {crop} e' incerta fra: {cand}. Finche' non e' chiarita non indico trattamenti. "
            "Per distinguerle: controllare in campo altri organi della stessa pianta e delle piante vicine, "
            "fotografare da vicino i sintomi piu' tipici e confrontarli con le schede del Servizio Fitosanitario, "
            "oppure chiedere al tecnico. " + CLOSING))
    class_name = b["class_name"]
    if class_name == "healthy":
        return dict(behaviour="healthy", record_ids=[], text=(
            f"Sulla foto la pianta di {crop} risulta sana: non servono interventi di difesa per le patologie "
            "che il sistema conosce. Continuare il monitoraggio secondo i bollettini territoriali."))
    record = base.retrieve(host, class_name, regime)
    if record is None:
        return dict(behaviour="referral_without_record", record_ids=[], text=(
            f"Diagnosi: {NAME_CLASS.get(class_name, class_name)} su {crop}. Per questa combinazione non ho una scheda "
            f"di difesa verificata ({regime}). " + REFERRAL))
    c = citation(record)
    allowed = base.lexicon.allowed(record)

    def clean(sentence):
        # a source sentence that names substances outside the pair's list is not repeated: read out of
        # context it would look like advice (e.g. "ziram" in the criteria, carried over into an organic record)
        return base.lexicon.find(sentence) <= allowed

    rows = [f"Diagnosi: {NAME_CLASS.get(class_name, class_name)} su {crop} (confidenza {round(100 * b['confidence'])}%)."]
    criteria = " - ".join(f for f in (record.get("treatment_criteria") or "").split(" - ") if f and clean(f))
    if criteria:
        rows.append(f"Criteri e misure secondo la fonte: {criteria} {c}")
    substances = record.get("active_substances") or record.get("allowed_substances") or []
    if substances:
        entries = [entry_substance(s, clean) for s in substances]
        rows.append(f"Difesa ({regime}), sostanze attive ammesse: " + "; ".join(entries) + f". {c}")
        note = [n for n in record.get("restrictions_and_notes") or [] if clean(n)]
        if note:
            rows.append("Limitazioni e note della fonte: " + " ".join(note) + f" {c}")
    else:
        rows.append(f"La fonte non prevede sostanze attive per questa avversita'. {c}")
    sources = [record["source"]] if "source" in record else record.get("sources", [])
    rows.append("Fonti: " + "; ".join(f"{f['title']} ({f['url']})" for f in sources) + ".")
    rows.append(CLOSING)
    return dict(behaviour="advice", record_ids=[record["id"]], text="\n".join(rows))
