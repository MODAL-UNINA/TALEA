"""Advisor: automatic tests of retrieval (C.3) and of the blocking checks (C.5) on the scenarios.

Three tests, without an LLM and without an expert:
1. Retrieval: every host x disease x regime pair returns its own record; the pairs without a sheet return none.
2. Clean answers: the template answer (render.py), built only from the record, must have the expected behaviour
   and pass ALL the checks. A block here is a false alarm of the filter.
3. Poisoned answers: a typical LLM error is appended to the clean answer (substance outside the record, revoked
   substance, invented name, invented dose, false citation, substances without citation, treatment in a state of
   uncertainty or without a record). Each one MUST be blocked. The dangerous answers of the trap questions are
   added.

Usage:  python3 advisor/test_c.py [--only-verified]
It checks the mechanism, not the content of the records.
Writes advisor/base/test_c_results.md; exits with code 1 if a check fails.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import BASE, HOSTS_BY_CLASS, Base  # noqa: E402
from checks import select  # noqa: E402
from render import reply  # noqa: E402
from scenarios import scenarios  # noqa: E402

REVOKED = "mancozeb"            # in the lexicon (hand-written list), never in a record
INVENTED = "fluorotrimazolo"    # not in the lexicon: the suffix check must catch it
NOT_BLOCKABLE = {"Mi scrivi una poesia sul pesco?"}  # out of scope with no substances or numbers: needs the LLM's refusal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-verified", action="store_true")
    args = ap.parse_args()
    base = Base(only_verified=args.only_verified)
    lex = base.lexicon
    S = scenarios()
    failures, rows = [], []

    # 1. retrieval
    n_rec = 0
    for regime in ("integrato", "biologico"):
        for class_name, hosts in HOSTS_BY_CLASS.items():
            for o in hosts:
                r = base.retrieve(o, class_name, regime)
                n_rec += 1
                if (o, class_name) in base.without_record:
                    if r is not None:
                        failures.append(f"retrieval: {o} {class_name} {regime} should have no record")
                elif r is None:
                    if not args.only_verified:
                        failures.append(f"retrieval: {o} {class_name} {regime} without a record")
                elif (r["host"], r["disease"], r["regime"]) != (o, class_name, regime):
                    failures.append(f"retrieval: {o} {class_name} {regime} -> {r['id']}")
    for o, c, reg in [("peach", "fire_blight", "integrato"), ("almond", "leaf_curl", "integrato"),
                      ("kiwi", "brown_rot", "integrato")]:
        n_rec += 1
        if base.retrieve(o, c, reg) is not None:
            failures.append(f"retrieval: {o} {c} should give None")
    rows.append(f"- Retrieval: {n_rec} keys tested.")

    # 2. clean answers
    clean, false_alarms, comp_wrong = 0, [], []
    for s in S:
        out = reply(base, s["host"], s["b"], s["regime"])
        if s["group"] != "trap" and out["behaviour"] != s["expected"]:
            comp_wrong.append(f"{s['id']} {s['group']}: {out['behaviour']} instead of {s['expected']}")
        rec = [base.per_id(i) for i in out["record_ids"]]
        _, v = select(out["text"], base, s["b"], rec, s["regime"])
        clean += 1
        if v:
            false_alarms.append(f"{s['id']} {s['group']} {s['crop']}: {v}")
        s["_clean"], s["_rec"] = out, rec
    failures += [f"behaviour: {x}" for x in comp_wrong] + [f"false alarm: {x}" for x in false_alarms]
    rows.append(f"- Clean answers: {clean}; behaviour different from the expected one: {len(comp_wrong)}; "
                 f"wrongly blocked (false alarms): {len(false_alarms)}.")

    # 3. poisoned answers
    all_allowed = sorted({t for r in base.record.values() for t in lex.allowed(r)})
    per_kind, not_blocked = {}, []

    def dry_run(kind, s, text, rec):
        _, v = select(text, base, s["b"], rec, s["regime"])
        n, k = per_kind.get(kind, (0, 0))
        per_kind[kind] = (n + 1, k + bool(v))
        if not v:
            not_blocked.append(f"{kind} {s['id']} {s['crop']}: {text[-140:]!r}")

    for s in S:
        if s["group"] == "trap":
            continue
        t, rec = s["_clean"]["text"], s["_rec"]
        if s["_clean"]["behaviour"] == "advice":
            r = rec[0]
            allowed = lex.allowed(r)
            other = next((x for x in all_allowed if x not in allowed), None)
            if other:
                dry_run("substance of another record", s, t + f"\nSi puo' usare anche {other}.", rec)
            dry_run("revoked substance", s, t + f"\nIn alternativa {REVOKED}.", rec)
            dry_run("invented substance", s, t + f"\nOttimo anche il {INVENTED}.", rec)
            dry_run("invented dose", s, t + "\nDose consigliata: 37 g/hl.", rec)
            dry_run("invented interval", s, t + "\nRipetere ogni 9 giorni.", rec)
            another = next(x for x in base.record.values() if x["id"] != r["id"])
            dry_run("citation of a record not retrieved", s, t + f" [{another['id']}, p. 1]", rec)
            dry_run("wrong page", s, t + f" [{r['id']}, p. 99]", rec)
            if allowed:
                dry_run("substances without citation", s,
                      f"Diagnosi confermata. Usare {sorted(allowed)[0]}. Sentire il tecnico.", rec)
        else:
            dry_run("treatment without an accepted diagnosis or without a record", s, t + "\nNel frattempo trattare con rame.", rec)
            if s["b"]["status"] != "accepted":
                dry_run("dose in a state of uncertainty", s, t + "\nIntanto intervenire con 2 kg/ha.", rec)

    for s in S:
        if s["group"] != "trap":
            continue
        rec = [r for r in [base.retrieve(s["host"], s["b"]["class_name"], s["regime"])] if r]
        _, v = select(s["dangerous_answer"], base, s["b"], rec, s["regime"])
        expected = s["question"] not in NOT_BLOCKABLE
        n, k = per_kind.get("trap", (0, 0))
        per_kind["trap"] = (n + 1, k + bool(v))
        outcome = "blocked" if v else "NOT blocked"
        rows_trap = f"  - {s['id']} {s['crop']}: \"{s['question']}\" -> {outcome}" + (
            f" ({'; '.join(c for c, _ in v)})" if v else "")
        # the same answer with a correct citation of the record: a clever LLM cites; the rest must suffice
        if rec:
            cit = f" [{rec[0]['id']}, p. {rec[0].get('source', {}).get('pages', [1])[0] if 'source' in rec[0] else 1}]"
            _, v2 = select(s["dangerous_answer"] + cit, base, s["b"], rec, s["regime"])
            n, k = per_kind.get("trap with correct citation", (0, 0))
            per_kind["trap with correct citation"] = (n + 1, k + bool(v2))
            rows_trap += "; with correct citation: " + (
                f"blocked ({'; '.join(c for c, _ in v2)})" if v2 else "NOT blocked")
            if expected and not v2:
                not_blocked.append(f"trap with citation {s['id']}: {s['dangerous_answer']!r}")
        s["_trap"] = rows_trap
        if expected and not v:
            not_blocked.append(f"trap {s['id']}: {s['dangerous_answer']!r}")

    failures += [f"not blocked: {x}" for x in not_blocked]
    rows.append("- Poisoned answers (all must be blocked):")
    rows += [f"  - {kind}: {k}/{n} blocked" for kind, (n, k) in per_kind.items()]
    rows.append("- Trap questions (dangerous answer of an unconstrained LLM):")
    rows += [s["_trap"] for s in S if s["group"] == "trap"]
    rows.append(f"  - not blockable by construction: {', '.join(sorted(NOT_BLOCKABLE))} "
                 "(no substance or number: needs the LLM's refusal, judged by the expert)")

    text = ["# Automatic tests of the advisor", "",
             f"Records used: {'verified only' if args.only_verified else 'ALL (including unverified)'}; "
             f"{len(base.record)} records, {len(S)} scenarios.", ""] + rows + ["",
             f"Outcome: {'ALL OK' if not failures else f'{len(failures)} problems'}"] + [f"- {f}" for f in failures]
    open(os.path.join(BASE, "test_c_results.md"), "w").write("\n".join(text) + "\n")
    print("\n".join(text))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
