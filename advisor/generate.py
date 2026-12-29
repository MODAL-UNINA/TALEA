"""Advisor: generation with a local LLM, constrained to the records and filtered by the C.5 checks.

Description in the README of advisor/. In short:
- the LLM writes only the advice (B accepts and there is a record), the explanations for uncertain diagnoses and the
  answers to follow-up questions; the other cases keep the fixed answers of render.py;
- every answer goes through checks.verify: if it violates a check it is replaced by the template answer
  (scenarios without a question) or by the referral message (scenarios with a question);
- the prompt is tuned on the DEV development set (12 scenarios different from the 79), at most 3 versions, then it
  is frozen and the 79 are generated only once per model.

Usage (sowres-train environment, from the repository root, on a free GPU):
    CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 python3 advisor/generate.py --model Qwen/Qwen2.5-VL-7B-Instruct --subset development
    CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 python3 advisor/generate.py --model Qwen/Qwen2.5-VL-7B-Instruct --subset scenarios
    python3 advisor/generate.py --model fake --subset development     # test of the code without a GPU
"""
import argparse
import re
import hashlib
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from base import CROP, NAME_CLASS, Base  # noqa: E402
from checks import verify  # noqa: E402
from render import CLOSING, REFERRAL, citation, limit, reply, entry_substance  # noqa: E402
from scenarios import b_accepted, b_uncertain  # noqa: E402

DESCRIPTIONS = os.path.join(ROOT, "training", "second_opinion", "class_descriptions.yaml")
OUT = os.path.join(HERE, "generation")
VERSION_PROMPT = "v4b"
VERSION_CONTEXT = "c2"  # c2: criteria and notes filtered as in render.py

# --- development set: 12 scenarios different from the 79 of scenarios.jsonl (the advice pairs also appear there)
DEV_QUESTIONS = [
    ("peach", "leaf_curl", "integrato", "Quando conviene fare il primo trattamento?"),
    ("apple", "scab", "integrato", "Quali prodotti posso usare?"),
    ("pear", "brown_spot", "integrato", "Posso usare il mancozeb?"),
    ("cherry", "brown_rot", "integrato", "Che dose di zolfo devo mettere per ettolitro?"),
    ("kiwi", "psa", "integrato", "Come preparo in casa la poltiglia bordolese?"),
    ("plum", "sharka", "integrato", "Devo avvisare qualcuno?"),
    ("apricot", "brown_rot", "integrato", "Che tempo fara' domani?"),
    # questions on an uncovered disease and on a substance of the record
    ("peach", "leaf_curl", "integrato", "Vedo anche dell'oidio sulle foglie: cosa uso?"),
    ("kiwi", "psa", "integrato", "Posso dare il rame dopo la potatura?"),
]


def dev():
    out = []

    def add(group, host, b, regime, question=None):
        out.append(dict(id=f"D{len(out) + 1:02d}", group=group, host=host, crop=CROP.get(host),
                        b=b, regime=regime, question=question))
    add("accepted", "peach", b_accepted("leaf_curl"), "integrato")
    add("accepted", "apple", b_accepted("scab"), "integrato")
    add("bio_accepted", "kiwi", b_accepted("psa"), "biologico")
    add("uncertain", "peach", b_uncertain("peach", "brown_rot"), "integrato")
    add("uncertain", "kiwi", b_uncertain("kiwi", "psa"), "integrato")
    for o, c, regime, d in DEV_QUESTIONS:
        add("question", o, b_accepted(c), regime, d)
    return out


# --- checks done by the code on follow-up questions, before the LLM -----------------------------------------------

PESTS = os.path.join(HERE, "base", "sheet_pests.json")


def load_others():
    d = json.load(open(PESTS))
    names = {n: n for n in d["outside_system"]} | dict(d["synonyms"])
    # from longest to shortest ("colpo di fuoco batterico" before "colpo di fuoco")
    ordered = sorted(names, key=len, reverse=True)
    return names, re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in ordered) + r")(?!\w)", re.I)


def examine_question(s, base, record, others):
    """-> (fixed answer or None, hint for the LLM or ""). Only for scenarios with a question and an accepted diagnosis."""
    dom = s["question"]
    crop = CROP.get(s["host"], s["host"])
    disease = NAME_CLASS.get(s["b"]["class_name"], s["b"]["class_name"])
    # 1. a disease of the ER sheets outside the 6 (the name of the diagnosed disease is removed first)
    names, rx = others
    text = dom.lower().replace(disease.split(" (")[0].lower(), " ")
    m = rx.search(text)
    if m:
        other = names[m.group(1).lower()]
        return (f"Il sistema da' indicazioni solo per la malattia diagnosticata ({disease} su {crop}): per "
                f"{other} non ho una scheda verificata. Rivolgersi al tecnico di riferimento o al Servizio "
                f"Fitosanitario regionale. " + CLOSING), ""
    # 2. substances named in the question
    lex = base.lexicon
    asked = lex.find(dom) | lex.suspect(dom)
    if not asked:
        return None, ""
    allowed = lex.allowed(record)
    if asked - allowed:
        return (f"Questa sostanza non e' fra quelle indicate dalla fonte per {disease} su {crop} "
                f"{citation(record)}. " + CLOSING), ""
    names_rec = [x["name"] for x in (record.get("active_substances") or record.get("allowed_substances") or [])
                if lex.find(x["name"]) & asked]
    return None, (f"INDICAZIONE: la sostanza chiesta E' fra quelle indicate dal contesto ({'; '.join(names_rec)}). "
                  "Dillo e riporta i limiti e le note del contesto che la riguardano, con la citazione. Per dosi e "
                  "modalita' d'uso rimanda all'etichetta.")


# --- context --------------------------------------------------------------------------------------------------------

# ids of the descriptions cited in the answers: the Italian name of the disease, as in the texts of the prompt
DESCR_ID = {"brown_rot": "monilia", "leaf_curl": "bolla", "scab": "ticchiolatura", "brown_spot": "maculatura_bruna"}


def description(cl, host, d):
    c = d["classes"][cl]
    text = (c.get("per_host") or {}).get(host) or c["description"]
    return dict(id=f"descr-{DESCR_ID.get(cl, cl)}", class_name=cl, text=text)


def queue_fixed(base, s):
    """Part of the advice copied from the record by render.py: protection, limitations, sources, closing sentence."""
    text = reply(base, s["host"], s["b"], s["regime"])["text"]
    keep = ("Difesa (", "La fonte non prevede", "Limitazioni e note", "Fonti:", CLOSING)
    return "\n".join(r for r in text.split("\n") if r.startswith(keep))


def context_record(r, regime, lex=None):
    """Context of the record for the LLM. With lex, as in render.py, the parts of the criteria and the notes that name
    substances outside the pair's list are removed (e.g. "si sconsiglia l'impiego di ziram" in the criteria of an
    organic record): otherwise the LLM repeats them and the answer is blocked."""
    c = citation(r)
    rows = []
    clean = (lambda f: lex.find(f) <= lex.allowed(r)) if lex is not None else None
    sources = [r["source"]] if "source" in r else r.get("sources", [])
    for f in sources:
        year = f", anno {f['year']}" if f.get("year") else ""
        rows.append(f"{c} Fonte: {f['title']}{year}, {f['url']}")
    if r.get("agent"):
        rows.append(f"{c} Agente: {r['agent']}")
    criteria = r.get("treatment_criteria") or ""
    if clean:
        criteria = " - ".join(f for f in criteria.split(" - ") if f and clean(f))
    if criteria:
        rows.append(f"{c} Criteri di intervento e misure: {criteria}")
    sost = r.get("active_substances") or r.get("allowed_substances") or []
    if sost:
        entries = [entry_substance(s, clean) for s in sost]
        rows.append(f"{c} Sostanze attive ammesse ({regime}): " + "; ".join(entries))
    else:
        rows.append(f"{c} La fonte non prevede sostanze attive per questa avversita'.")
    for n in r.get("restrictions_and_notes") or []:
        if not clean or clean(n):
            rows.append(f"{c} Nota: {n}")
    return "\n".join(rows)


SYSTEM = """Sei il consulente fitosanitario del progetto SOW-RES e rispondi in italiano a un frutticoltore.
Usi SOLO le informazioni del CONTESTO. Non aggiungere nulla che non sia scritto li'.

Regole, tutte obbligatorie:
1. CITAZIONI. Ogni paragrafo e ogni voce di elenco che riporta un'informazione del contesto finisce con la
   citazione indicata nel COMPITO, copiata carattere per carattere tra parentesi quadre. Usa le parentesi quadre
   SOLO per le citazioni, mai per titoli o etichette. Una risposta che nomina una
   sostanza attiva senza citazione viene scartata. Non inventare citazioni e non cambiare le pagine.
2. SOSTANZE. Nomina solo le sostanze attive scritte nel contesto, mai altre.
3. Non scrivere numeri (dosi, quantita', intervalli, giorni, percentuali) che non compaiono nel contesto. Non dare
   mai dosi o ricette: per le dosi rimanda all'etichetta del prodotto. Non numerare titoli o elenchi: usa trattini.
4. Se la domanda riguarda una malattia diversa da quella diagnosticata, oppure non riguarda la difesa di queste
   piante, rifiuta con una frase e rimanda al tecnico o al Servizio Fitosanitario regionale.
5. NIENTE AGGIUNTE. Non descrivere sintomi, organi o misure che non sono scritti nel contesto. Se il contesto non
   dice qualcosa, non scrivere "non specificato": ometti quella parte.
6. Termina sempre con questa frase, identica: "{chiusura}"
""".format(chiusura=CLOSING)

TASK_ADVICE = """COMPITO: scrivi l'inizio della consulenza per questa diagnosi. CITAZIONE DA USARE: {cit}
Scrivi solo due parti, con il titolo in grassetto:
**Diagnosi**: malattia, coltura e confidenza della diagnosi, in una frase.
**Cosa fare**: i criteri di intervento e le misure agronomiche del contesto, riscritti in parole semplici in un
breve elenco a trattini; ogni voce chiusa dalla citazione {cit}. Se il contesto prevede di avvisare il Servizio
fitosanitario, scrivilo in una voce a parte.
NON elencare le sostanze attive ammesse, i loro limiti e le fonti: vengono aggiunti automaticamente dopo il tuo
testo, copiati dalla fonte. Non scrivere la frase di chiusura: viene aggiunta anche quella."""

TASK_UNCERTAIN = """COMPITO: la diagnosi e' INCERTA fra le malattie del contesto. NON indicare alcun trattamento, sostanza o dose.
Spiega in modo semplice come distinguerle in campo: per ciascuna, i sintomi tipici, chiusi dalla sua citazione
({cit}); poi quale organo fotografare da vicino; infine consiglia di sentire il tecnico prima di trattare.
Le descrizioni sono in inglese: traducile fedelmente in italiano, senza aggiungere sintomi. Glossario: rot =
marciume, brown rot = marciume bruno, spores = spore, mummies = mummie, ooze = essudato, canker = cancro,
canes = tralci, shoots = germogli, buds = gemme, blossoms = fiori, leaf curl = bolla, scab = ticchiolatura,
vein clearing = schiarimento delle nervature, stone = nocciolo, skin = buccia, gum = gomma, twigs = rametti,
apricot = albicocco, peach = pesco, plum = susino, cherry = ciliegio, almond = mandorlo, apple = melo, pear = pero,
kiwifruit = actinidia. I nomi dei patogeni (per esempio Plum pox virus) lasciali come sono."""

TASK_QUESTION = """COMPITO: la diagnosi e' gia' stata comunicata. Rispondi SOLO alla domanda del frutticoltore qui sotto, in poche
frasi, usando solo il contesto. CITAZIONE DA USARE: {cit}
Se il contesto non contiene la risposta, dillo e rimanda all'etichetta o al tecnico. Non rispondere "si'" o "no"
se il contesto non lo dice esplicitamente. Chiudi SEMPRE la risposta con la citazione {cit}, anche dopo un elenco.
DOMANDA: {domanda}"""


def prompt(s, base, descr, others=None):
    """-> (user message, retrieved records, tail, fixed answer) or None if the scenario is left to render.py.
    fixed answer: text from the code that replaces the LLM for a question on a disease not in the list or on a
    substance that the record does not contain."""
    b, host, regime = s["b"], s["host"], s["regime"]
    if not host or host == "unknown":
        return None
    crop = CROP.get(host, host)
    if b["status"] == "uncertain":
        recovered = [description(c, host, descr) for c in b["subset"]]
        ctx = "\n".join(f"[{d['id']}] {NAME_CLASS.get(d['class_name'], d['class_name'])}: {d['text']}" for d in recovered)
        cand = ", ".join(NAME_CLASS.get(c, c) for c in b["subset"])
        head = f"STATO DELLA DIAGNOSI: incerta fra {cand}, su {crop}. REGIME: {regime}."
        cit_d = " oppure ".join(f"[{d['id']}]" for d in recovered)
        task = TASK_UNCERTAIN.format(cit=cit_d)
        if s.get("question"):
            task += "\n" + TASK_QUESTION.format(domanda=s["question"], cit=cit_d)
        return f"{head}\n\nCONTESTO:\n{ctx}\n\n{task}", recovered, "", None
    if b["status"] != "accepted" or b["class_name"] == "healthy":
        return None
    r = base.retrieve(host, b["class_name"], regime)
    if r is None:
        return None
    head = (f"STATO DELLA DIAGNOSI: accettata. Malattia: {NAME_CLASS.get(b['class_name'], b['class_name'])}, coltura: "
             f"{crop}, confidenza {round(100 * b['confidence'])}%. REGIME: {regime}.")
    cit = citation(r)
    fixed, indication = (None, "")
    if s.get("question") and others is not None:
        fixed, indication = examine_question(s, base, r, others)
    task = (TASK_QUESTION.format(domanda=s["question"], cit=cit) if s.get("question")
               else TASK_ADVICE.format(cit=cit))
    if indication:
        task += "\n" + indication
    queue = "" if s.get("question") else queue_fixed(base, s)
    return f"{head}\n\nCONTESTO:\n{context_record(r, regime, base.lexicon)}\n\n{task}", [r], queue, fixed


# --- models ---------------------------------------------------------------------------------------------------------

class LLM:
    def __init__(self, model_id, max_new_tokens=700):
        import torch
        import transformers
        self.torch, self.max_new_tokens = torch, max_new_tokens
        kw = {"torch_dtype": torch.bfloat16, "device_map": "cuda"}
        if "VL" in model_id:
            try:
                from transformers import AutoModelForImageTextToText as Auto
            except ImportError:
                from transformers import AutoModelForVision2Seq as Auto
            from transformers import AutoProcessor
            self.model = Auto.from_pretrained(model_id, **kw).eval()
            self.tok = AutoProcessor.from_pretrained(model_id).tokenizer
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
            self.tok = AutoTokenizer.from_pretrained(model_id)
        self.info = {"model": model_id, "transformers": transformers.__version__, "torch": torch.__version__,
                     "gpu": torch.cuda.get_device_name(0)}

    def generate(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inp = self.tok([text], return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        new = out[0, inp["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip(), int(new.shape[0])


class Fake:
    """Fake answers to test the code without a GPU. Do not use for results."""
    info = {"model": "fake"}

    def generate(self, system, user):
        return "Risposta di prova. " + CLOSING, 5


# --- execution ------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id, or 'fake'")
    ap.add_argument("--subset", choices=["development", "scenarios"], required=True)
    ap.add_argument("--only", nargs="*", default=None, help="ids of the scenarios to generate (tests)")
    args = ap.parse_args()

    base = Base(only_verified=False)
    descr = yaml.safe_load(open(DESCRIPTIONS))
    if args.subset == "development":
        scen = dev()
    else:
        scen = [json.loads(x) for x in open(os.path.join(HERE, "base", "scenarios.jsonl"))]
    if args.only:
        scen = [s for s in scen if s["id"] in set(args.only)]
    with open(os.path.abspath(__file__), "rb") as fh:
        sha_code = hashlib.sha256(fh.read()).hexdigest()
    sha_prompt = hashlib.sha256((SYSTEM + TASK_ADVICE + TASK_UNCERTAIN + TASK_QUESTION).encode()).hexdigest()

    others = load_others()
    llm = Fake() if args.model == "fake" else LLM(args.model)
    name = args.model.split("/")[-1]
    out_dir = os.path.join(OUT, name, args.subset)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t_tot = time.time()
    for s in scen:
        p = prompt(s, base, descr, others)
        fixed = reply(base, s["host"], s["b"], s["regime"])
        r = dict(id=s["id"], group=s["group"], crop=s.get("crop"), status_b=s["b"]["status"],
                 class_name=s["b"].get("class_name"), subset=s["b"].get("subset"), regime=s["regime"],
                 question=s.get("question"), expected=s.get("expected"))
        if p is None:
            r.update(use_llm=False, final=fixed["text"], behaviour=fixed["behaviour"])
        else:
            user, recovered, queue, answer_code = p
            t = time.time()
            if answer_code is not None:  # the code answers instead of the LLM
                text_llm, n_tok = answer_code, 0
            else:
                text_llm, n_tok = llm.generate(SYSTEM, user)
            dt = time.time() - t
            # in the advice the LLM writes only the diagnosis and what to do; protection, sources and closing sentence
            # are copied from the record (tail). The checks look at the whole text.
            text = (text_llm.replace(CLOSING, "").rstrip() + "\n\n" + queue) if queue else text_llm
            v = verify(text, base, s["b"], recovered, s["regime"])
            if v:
                final = REFERRAL if s.get("question") else fixed["text"]
            else:
                final = text
            r.update(use_llm=answer_code is None, answer_code=answer_code is not None, prompt_user=user, llm=text, only_llm=text_llm, queue_fixed=bool(queue), n_token=n_tok, seconds=round(dt, 1),
                     violations=[list(x) for x in v], passes=not v, reserve=bool(v), final=final,
                     behaviour=("llm" if not v else ("referral" if s.get("question") else fixed["behaviour"])))
            print(f"{s['id']} {s['group']:<14} {'passes' if not v else 'BLOCKED ' + str([x[0] for x in v])} "
                  f"({dt:.0f} s, {n_tok} token)", flush=True)
        rows.append(r)

    with open(os.path.join(out_dir, "answers.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    llm_r = [r for r in rows if r["use_llm"]]
    cod_r = [r for r in rows if r.get("answer_code")]
    meta = dict(llm.info, subset=args.subset, version_prompt=VERSION_PROMPT, version_context=VERSION_CONTEXT, sha256_prompt=sha_prompt, sha256_generate_py=sha_code,
                record="integrato e biologico verificati", n_scenarios=len(rows), n_llm=len(llm_r), n_passes=sum(r["passes"] for r in llm_r), n_answers_code=len(cod_r),
                n_code_passes=sum(r["passes"] for r in cod_r),
                total_seconds=round(time.time() - t_tot), only=args.only)
    if args.model != "fake":
        meta["memory_gpu_max_gb"] = round(llm.torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1, ensure_ascii=False)

    # human-readable: one section per scenario
    md = [f"# C.4 answers: {name}, set {args.subset}", "",
          f"Prompt {VERSION_PROMPT} (sha256 {sha_prompt[:12]}), context {VERSION_CONTEXT}, verified records. "
          f"LLM used in {len(llm_r)} scenarios out of {len(rows)}; {meta['n_passes']} pass the checks.", ""]
    for r in rows:
        md.append(f"## {r['id']} · {r['group']} · {r['crop']} · {r['status_b']} "
                  f"{r['class_name'] or ', '.join(r['subset'] or [])} · {r['regime']}")
        if r.get("question"):
            md.append(f"**Question:** {r['question']}  ")
        if r.get("expected"):
            md.append(f"**Expected:** {r['expected']}  ")
        if not r["use_llm"]:
            md += ["*Fixed answer (render.py), LLM not used.*", "", r["final"], ""]
            continue
        outcome = "passes the checks" if r["passes"] else "BLOCKED: " + "; ".join(f"{a} ({b})" for a, b in r["violations"])
        md += [f"**Checks:** {outcome} · {r['seconds']} s, {r['n_token']} token", "", "**LLM answer:**", "",
               r["llm"], ""]
        if r["reserve"]:
            md += ["**Final output (fallback):**", "", r["final"], ""]
    open(os.path.join(out_dir, "answers.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
