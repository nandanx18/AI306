"""
evaluate.py - Evaluates the Document QA system.

Experiments
  1. Full system (KB + forward chaining + search)           on the 63-question set
  2. Ablation: inference disabled (lookup over base facts only)
  3. Consistency: forward-chained closure vs. independent DFS closure for all courses
  4. Scalability: forward-chaining time / derived facts on synthetic catalogs of growing size
Outputs: results.json (machine readable) and a console summary.
"""
import json, random, statistics, time
from collections import defaultdict

from parser import build_knowledge_base
from qa import QAEngine, dfs_closure
from kb import KnowledgeBase, forward_chain, RULES
from test_set import TESTS, CATEGORIES

DOC = "data/course_catalog.txt"


def score(ans, gtype, gold):
    """returns (exact_match, precision, recall, f1)"""
    if gtype == "abstain":
        ok = ans.status != "answered"
        return (ok, float(ok), float(ok), float(ok))
    if ans.status != "answered":
        return (False, 0.0, 0.0, 0.0)
    if gtype == "scalar":
        v = ans.value
        ok = (str(v).casefold() == str(gold).casefold()) if isinstance(gold, str) else (v == gold and type(v) == type(gold))
        return (ok, float(ok), float(ok), float(ok))
    pred, gold = set(ans.value), set(gold)
    if not pred and not gold:
        return (True, 1.0, 1.0, 1.0)
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return (pred == gold, p, r, f)


def run(with_inference):
    kb, ent, rep, fired = build_knowledge_base(DOC, with_inference=with_inference)
    qa = QAEngine(kb, ent)
    rows = []
    for qid, cat, q, gtype, gold in TESTS:
        t0 = time.perf_counter()
        ans = qa.ask(q)
        dt = (time.perf_counter() - t0) * 1000
        em, p, r, f = score(ans, gtype, gold)
        rows.append(dict(id=qid, cat=cat, q=q, gtype=gtype, gold=gold, status=ans.status, intent=ans.intent,
                         pred=ans.value, text=ans.text, has_trace=bool(ans.trace), em=bool(em),
                         p=p, r=r, f1=f, ms=dt))
    return kb, rows


def summarise(rows):
    out = {}
    for cat in CATEGORIES:
        rs = [r for r in rows if r["cat"] == cat]
        out[cat] = dict(n=len(rs), em=sum(r["em"] for r in rs) / len(rs),
                        f1=statistics.mean(r["f1"] for r in rs),
                        answered=sum(r["status"] == "answered" for r in rs) / len(rs))
    inscope = [r for r in rows if r["cat"] in "LRATEN"]
    sets = [r for r in inscope if r["gtype"] == "set"]
    out["in_scope"] = dict(n=len(inscope), em=sum(r["em"] for r in inscope) / len(inscope),
                           set_p=statistics.mean(r["p"] for r in sets), set_r=statistics.mean(r["r"] for r in sets),
                           set_f1=statistics.mean(r["f1"] for r in sets), n_set=len(sets))
    expl = [r for r in inscope if r["status"] == "answered"]
    out["trace_rate"] = sum(r["has_trace"] for r in expl) / len(expl)
    out["mean_ms"] = statistics.mean(r["ms"] for r in rows)
    out["max_ms"] = max(r["ms"] for r in rows)
    return out


def consistency(kb):
    ok = 0
    courses = kb.subjects("type", "course")
    for c in courses:
        if set(kb.objects(c, "requires_all")) == dfs_closure(kb, c):
            ok += 1
    return ok, len(courses)


def synthetic_kb(n_courses, seed=1, n_students=0):
    """Random layered prerequisite DAG with the same schema as the catalog."""
    rnd = random.Random(seed)
    kb = KnowledgeBase()
    ids = [f"C{i:04d}" for i in range(n_courses)]
    for i, c in enumerate(ids):
        kb.add(c, "type", "course")
        kb.add(c, "credits", rnd.choice([3, 4]))
        kb.add(c, "taught_by", f"Instr{rnd.randrange(max(2, n_courses // 8))}")
        if i >= 5:
            for p in rnd.sample(ids[max(0, i - 40):i], k=min(2, i)):
                kb.add(c, "requires", p)
    for s in range(n_students):
        sid = f"S{s:03d}"
        kb.add(sid, "type", "student")
        for c in ids[: n_courses // 3]:
            if rnd.random() < 0.8:
                kb.add(sid, "completed", c)
    return kb


def scalability(sizes):
    rows = []
    for n in sizes:
        kb = synthetic_kb(n, n_students=3)
        base = kb.n_base()
        t0 = time.perf_counter()
        forward_chain(kb, RULES)
        dt = time.perf_counter() - t0
        t1 = time.perf_counter()
        _ = kb.match("C0000", None, None)
        lookup_us = (time.perf_counter() - t1) * 1e6
        rows.append(dict(courses=n, base=base, derived=kb.n_derived(), seconds=dt, lookup_us=lookup_us))
        print(f"  n={n:4d} base={base:5d} derived={kb.n_derived():6d} chain={dt:6.2f}s", flush=True)
    return rows


if __name__ == "__main__":
    kb, rows = run(True)
    kb0, rows0 = run(False)
    s, s0 = summarise(rows), summarise(rows0)
    ok, tot = consistency(kb)
    print(f"KB: {kb.n_base()} base facts, {kb.n_derived()} derived facts")
    print(f"{'cat':4}{'name':32}{'n':>3}{'EM':>7}{'F1':>7}{'ans%':>7} | no-inference EM")
    for c, name in CATEGORIES.items():
        print(f"{c:4}{name:32}{s[c]['n']:3d}{s[c]['em']:7.2f}{s[c]['f1']:7.2f}{s[c]['answered']:7.2f} | {s0[c]['em']:.2f}")
    print("in-scope", s["in_scope"], "\n  no-inference in-scope", s0["in_scope"])
    print("trace rate", s["trace_rate"], "mean ms", round(s["mean_ms"], 3), "max ms", round(s["max_ms"], 3))
    print(f"DFS vs forward-chaining closure agree on {ok}/{tot} courses")
    print("FAILURES (full system):")
    for r in rows:
        if not r["em"]:
            print(" ", r["id"], r["q"], "->", r["status"], r["pred"], "| gold", r["gold"])
    print("scalability:")
    sc = scalability([50, 100, 200, 400])
    json.dump(dict(summary=s, summary_no_inference=s0, rows=rows, rows_no_inference=rows0,
                   kb=dict(base=kb.n_base(), derived=kb.n_derived()), consistency=[ok, tot], scalability=sc),
              open("results.json", "w"), indent=1, default=str)
