"""
kb.py - Knowledge Base (triple store) and a small forward-chaining rule engine.

Knowledge representation : facts are (subject, predicate, object) triples (a Datalog-style fact base).
Inference               : Horn rules with stratified negation-as-failure, evaluated by
                          forward chaining to a fixed point. Every derived fact stores the rule and
                          the premises that produced it (provenance) so answers can be explained.
No NLP / RAG / ML is used anywhere in this module.
"""
from collections import defaultdict


def is_var(x):
    return isinstance(x, str) and x.startswith("?")


class KnowledgeBase:
    def __init__(self):
        self.facts = set()
        self.by_s = defaultdict(set)      # index: subject   -> facts
        self.by_p = defaultdict(set)      # index: predicate -> facts
        self.by_o = defaultdict(set)      # index: object    -> facts
        self.derivation = {}              # derived fact -> (rule name, [premise facts])
        self.source = {}                  # base fact -> line number in the source document

    # ---------------- assertion ----------------
    def add(self, s, p, o, rule=None, premises=None, line=None):
        f = (s, p, o)
        if f in self.facts:
            return False
        self.facts.add(f)
        self.by_s[s].add(f)
        self.by_p[p].add(f)
        self.by_o[o].add(f)
        if rule:
            self.derivation[f] = (rule, premises or [])
        elif line is not None:
            self.source[f] = line
        return True

    # ---------------- retrieval ----------------
    def match(self, s=None, p=None, o=None):
        """Return all facts matching the pattern (None = wildcard). Uses the smallest index."""
        cands = None
        for key, idx in ((s, self.by_s), (p, self.by_p), (o, self.by_o)):
            if key is not None:
                bucket = idx.get(key, set())
                if cands is None or len(bucket) < len(cands):
                    cands = bucket
        if cands is None:
            cands = self.facts
        return [f for f in cands
                if (s is None or f[0] == s) and (p is None or f[1] == p) and (o is None or f[2] == o)]

    def objects(self, s, p):
        return sorted(f[2] for f in self.match(s, p, None))

    def subjects(self, p, o):
        return sorted(f[0] for f in self.match(None, p, o))

    def one(self, s, p):
        r = self.objects(s, p)
        return r[0] if r else None

    def holds(self, s, p, o):
        return (s, p, o) in self.facts

    def n_base(self):
        return len(self.facts) - len(self.derivation)

    def n_derived(self):
        return len(self.derivation)

    # ---------------- explanation ----------------
    def explain(self, fact, depth=0, max_depth=3):
        """Return a list of text lines showing how a fact was derived."""
        pad = "  " * depth
        if fact in self.derivation:
            rule, prem = self.derivation[fact]
            lines = [f"{pad}{fmt(fact)}   [derived by {rule}]"]
            if depth < max_depth:
                for pf in prem:
                    lines += self.explain(pf, depth + 1, max_depth)
            return lines
        src = self.source.get(fact)
        tag = f"[document line {src}]" if src else "[asserted]"
        return [f"{pad}{fmt(fact)}   {tag}"]


def fmt(f):
    return f"{f[1]}({f[0]}, {f[2]})"


# =====================================================================
# Rule engine
# =====================================================================
class Rule:
    """body: list of patterns (s,p,o); a pattern may be wrapped as ('NOT', (s,p,o)) for negation as
    failure; ('NEQ', a, b) is an inequality test. head: a pattern. Variables start with '?'."""

    def __init__(self, name, body, head, stratum=0):
        self.name, self.body, self.head, self.stratum = name, body, head, stratum


def _subst(term, env):
    if isinstance(term, tuple):                      # composite key, e.g. (student, course)
        return tuple(_subst(t, env) for t in term)
    return env.get(term, term) if is_var(term) else term


def _has_var(term):
    if isinstance(term, tuple):
        return any(_has_var(t) for t in term)
    return is_var(term)


def _match_pattern(kb, pat, env):
    s, p, o = (_subst(t, env) for t in pat)
    qs = None if _has_var(s) else s
    qp = None if _has_var(p) else p
    qo = None if _has_var(o) else o
    for f in kb.match(qs, qp, qo):
        new = dict(env)
        ok = True
        for t, val in zip((s, p, o), f):
            if isinstance(t, tuple):
                continue                              # composite keys must be fully bound
            if is_var(t):
                if new.get(t, val) != val:
                    ok = False
                    break
                new[t] = val
        if ok:
            yield new, f


def _solve(kb, body, env, used):
    if not body:
        yield env, used
        return
    first, rest = body[0], body[1:]
    if first[0] == "NOT":                              # negation as failure (existential closure)
        if not any(True for _ in _match_pattern(kb, first[1], env)):
            yield from _solve(kb, rest, env, used)
    elif first[0] == "NEQ":
        if _subst(first[1], env) != _subst(first[2], env):
            yield from _solve(kb, rest, env, used)
    else:
        for new, f in _match_pattern(kb, first, env):
            yield from _solve(kb, rest, new, used + [f])


def forward_chain(kb, rules):
    """Evaluate rules stratum by stratum until no new fact is produced. Returns firing count."""
    fired = 0
    for stratum in sorted({r.stratum for r in rules}):
        layer = [r for r in rules if r.stratum == stratum]
        changed = True
        while changed:
            changed = False
            for r in layer:
                for env, used in list(_solve(kb, r.body, {}, [])):
                    h = tuple(_subst(t, env) for t in r.head)
                    if kb.add(*h, rule=r.name, premises=used):
                        changed = True
                        fired += 1
    return fired


# =====================================================================
# Domain rule base for the course catalog
# =====================================================================
RULES = [
    # ---- stratum 0 : monotonic rules over base facts ----
    Rule("R1 inverse-of-requires", [("?x", "requires", "?y")], ("?y", "unlocks", "?x")),
    Rule("R2a closure-base", [("?x", "requires", "?y")], ("?x", "requires_all", "?y")),
    Rule("R2b closure-step", [("?x", "requires", "?y"), ("?y", "requires_all", "?z")],
         ("?x", "requires_all", "?z")),
    Rule("R3 unlocks-closure", [("?z", "requires_all", "?x")], ("?x", "unlocks_all", "?z")),
    Rule("R4 same-instructor",
         [("?a", "taught_by", "?i"), ("?b", "taught_by", "?i"), ("NEQ", "?a", "?b")],
         ("?a", "same_instructor", "?b")),
    # ---- stratum 0 : what a student is still missing (negation as failure on base facts) ----
    Rule("R5 missing-direct",
         [("?s", "type", "student"), ("?c", "requires", "?p"), ("NOT", ("?s", "completed", "?p"))],
         (("?s", "?c"), "missing_direct", "?p")),
    Rule("R6 missing-all",
         [("?s", "type", "student"), ("?c", "requires_all", "?p"), ("NOT", ("?s", "completed", "?p"))],
         (("?s", "?c"), "missing_all", "?p")),
    # ---- stratum 1 : needs the derived missing_direct facts, so it runs after stratum 0 ----
    Rule("R7 eligible",
         [("?s", "type", "student"), ("?c", "type", "course"),
          ("NOT", ("?s", "completed", "?c")),
          ("NOT", (("?s", "?c"), "missing_direct", "?p"))],
         ("?s", "eligible_for", "?c"), stratum=1),
]
