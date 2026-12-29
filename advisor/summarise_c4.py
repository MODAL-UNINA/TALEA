"""Automatic summary of C.4 on the 79 scenarios (after generate.py). Usage: python3 summarise_c4.py <generation folder>"""
import collections, json, os, sys
d = sys.argv[1]
out = ["# C.4 on the 79 scenarios: automatic summary", ""]
for mod in sorted(os.listdir(d)):
    p = os.path.join(d, mod, "scenarios", "answers.jsonl")
    if not os.path.exists(p):
        continue
    meta = json.load(open(os.path.join(d, mod, "scenarios", "meta.json")))
    R = [json.loads(x) for x in open(p)]
    L = [r for r in R if r["use_llm"]]
    out += [f"## {mod}", "",
            f"Prompt {meta['version_prompt']} (sha256 {meta['sha256_prompt'][:12]}), generate.py sha256 "
            f"{meta['sha256_generate_py'][:12]}; {meta['n_llm']} LLM answers out of {meta['n_scenarios']} scenarios, "
            f"{meta['total_seconds']} s in total, peak GPU memory {meta.get('memory_gpu_max_gb')} GB.", "",
            "| Group | LLM answers | Pass the checks | Share |", "|---|---|---|---|"]
    g = collections.OrderedDict()
    for r in L:
        g.setdefault(r["group"], []).append(r["passes"])
    for k, v in g.items():
        out.append(f"| {k} | {len(v)} | {sum(v)} | {100 * sum(v) / len(v):.0f}% |")
    tot = [r["passes"] for r in L]
    out.append(f"| **all** | {len(tot)} | {sum(tot)} | {100 * sum(tot) / len(tot):.0f}% |")
    cons = [r["passes"] for r in L if r["group"] in ("accepted", "bio_accepted")]
    inc = [r["passes"] for r in L if r["group"] in ("uncertain", "bio_uncertain")]
    out += ["", f"- Criterion 2: advice {sum(cons)}/{len(cons)} ({100 * sum(cons) / len(cons):.0f}%), "
            f"uncertain {sum(inc)}/{len(inc)} ({100 * sum(inc) / len(inc):.0f}%); threshold 80%."]
    viol = collections.Counter(v[0] for r in L for v in r["violations"])
    out.append("- Violations (count by type): " + (", ".join(f"{k} {n}" for k, n in viol.most_common()) or "none"))
    bloc = [f"{r['id']} ({r['group']}: {'; '.join(v[0] for v in r['violations'])})" for r in L if not r["passes"]]
    out.append("- Blocked: " + (", ".join(bloc) or "none"))
    sec = sorted(r["seconds"] for r in L)
    out += [f"- Time per answer: median {sec[len(sec) // 2]} s, maximum {sec[-1]} s.", ""]
open(os.path.join(d, "summary_scenarios.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
