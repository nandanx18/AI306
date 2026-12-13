"""
qa.py - Question processing, reasoning and answer generation over the Knowledge Base.

Question processing is a *controlled query language* matcher: the question string is normalised
(lower-casing, punctuation removal), entity mentions are replaced by typed slots using exact
dictionary look-up against the KB entity table, and the result is unified with a fixed library of
query templates (regular expressions over slots). Each template maps to a symbolic handler that
retrieves facts from the KB and applies rules / search. There is no tokenizer, stemmer, POS tagger,
embedding, language model or retrieval-augmented generation anywhere in the pipeline.
"""
import re
from dataclasses import dataclass, field

from kb import fmt


@dataclass
class Answer:
    status: str                      # answered | no_answer | not_understood
    value: object = None             # python value used for evaluation (str / int / bool / list)
    text: str = ""                   # generated natural-language answer
    trace: list = field(default_factory=list)   # explanation / proof lines
    intent: str = ""


# ---------------------------------------------------------------- normalisation + entity linking
def normalise(q):
    q = q.lower().replace("'s", "")
    q = re.sub(r"[^a-z0-9\[\]:\s]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


class EntityLinker:
    def __init__(self, entities):
        self.labels = []
        for etype, table in entities.items():
            for label, ident in table.items():
                self.labels.append((normalise(label), etype, ident))
        self.labels.sort(key=lambda t: -len(t[0]))      # longest label first

    def link(self, q):
        s = normalise(q)
        for label, etype, ident in self.labels:
            tag = {"course": "C", "student": "S", "instructor": "I"}[etype]
            s = re.sub(rf"(?<![a-z0-9\[:]){re.escape(label)}(?![a-z0-9\]])", f"[{tag}:{ident}]", s)
        return s


SLOT = {
    "{C}":  r"(?:the |course )*\[C:(?P<c>[A-Z0-9]+)\]",
    "{C2}": r"(?:the |course )*\[C:(?P<c2>[A-Z0-9]+)\]",
    "{S}":  r"\[S:(?P<s>[A-Z0-9]+)\]",
    "{I}":  r"\[I:(?P<i>[^\]]+)\]",
    "{N}":  r"(?P<n>\d+)(?:st|nd|rd|th)?",
    "{T}":  r"(?P<t>core|elective)s?",
}


def compile_template(t):
    for k, v in SLOT.items():
        t = t.replace(k, v)
    return re.compile("^" + t + "$")


TEMPLATES = [   # (intent, [templates]) - order matters: specific before general
    ("same_instructor", [r"(?:do|does) {C} and {C2} (?:have|share) the same (?:instructor|professor|teacher)",
                         r"are {C} and {C2} taught by the same (?:instructor|professor|teacher)",
                         r"is {C} taught by the same (?:instructor|professor|teacher) as {C2}"]),
    ("is_prereq", [r"is {C} an? (?P<d>direct )?(?:indirect )?prerequisite (?:of|for) {C2}"]),
    ("chain_len", [r"what is the longest prerequisite chain (?:of|for|to) {C}",
                   r"how long is the prerequisite chain (?:of|for|to) {C}"]),
    ("credits_remaining", [r"how many credits does {S} (?:still )?need (?:to reach|to take|to complete|for) {C}",
                           r"how many credits remain for {S} to (?:reach|take|complete) {C}"]),
    ("missing_direct", [r"which direct prerequisites (?:is|does) {S} (?:missing|lack) for {C}"]),
    ("missing_all", [r"what (?:all )?(?:does|must) {S} (?:still )?(?:need|complete) before {C}",
                     r"which courses does {S} still need (?:to complete )?(?:before|for) {C}",
                     r"what is {S} missing for {C}"]),
    ("eligible_q", [r"is {S} eligible (?:for|to take|to register for|to enrol in|to enroll in) {C}",
                    r"can {S} (?:take|register for|enrol in|enroll in) {C}"]),
    ("eligible_list", [r"which courses can {S} (?:take|register for)(?: now| next)?",
                       r"what can {S} take(?: now| next)?",
                       r"which courses is {S} eligible for",
                       r"list (?:the )?courses {S} is eligible for"]),
    ("completed_q", [r"(?:has|have|did) {S} (?:already )?(?:completed|complete|finished|passed) {C}"]),
    ("prereq_all", [r"what are all the prerequisites (?:of|for) {C}",
                    r"what are the (?:indirect|transitive|complete|full) prerequisites (?:of|for) {C}",
                    r"(?:list|show) all (?:the )?prerequisites (?:of|for) {C}",
                    r"what are all prerequisites (?:of|for) {C}",
                    r"which courses must be completed (?:directly or indirectly )?before {C}"]),
    ("prereq_direct", [r"(?:what are |list |show )?(?:the )?(?:direct )?prerequisites (?:of|for) {C}",
                       r"what does {C} require"]),
    ("unlocks_all", [r"which courses (?:does|will) {C} eventually (?:lead to|unlock)",
                     r"which courses (?:does|will) {C} lead to",
                     r"(?:list )?(?:all )?courses (?:that )?(?:directly or indirectly )?depend on {C}"]),
    ("unlocks_direct", [r"which courses (?:does|will) {C} unlock",
                        r"what does {C} unlock",
                        r"which courses (?:directly )?(?:require|need) {C}",
                        r"which courses have {C} as an? (?:direct )?prerequisite"]),
    ("instructor_of", [r"who (?:teaches|is teaching|handles) {C}",
                       r"who is the (?:instructor|professor|teacher|faculty) (?:of|for) {C}",
                       r"name the (?:instructor|professor|teacher) (?:of|for) {C}"]),
    ("credits_of", [r"how many credits (?:is|does) {C}(?: have| carry)?",
                    r"how many credits (?:are there )?(?:in|for) {C}",
                    r"what are the credits (?:of|for) {C}"]),
    ("room_of", [r"where is {C} (?:held|taught|conducted)",
                 r"what is the room (?:number )?(?:of|for) {C}",
                 r"which room is {C}(?: held)? in"]),
    ("semester_of", [r"(?:in )?which semester is {C}(?: offered| taught| conducted| held)?",
                     r"what semester is {C}(?: offered)? in"]),
    ("type_of", [r"is {C} (?:a )?core or elective",
                 r"what type of course is {C}"]),
    ("is_type", [r"is {C} an? {T}(?: course)?"]),
    ("courses_by_instructor", [r"which courses (?:does|is) {I} (?:teach|teaching)",
                               r"what does {I} teach",
                               r"(?:list )?(?:the )?courses taught by {I}"]),
    ("credits_in_semester", [r"what is the total credits (?:in|for|of) semester {N}",
                             r"how many credits (?:are there )?in semester {N}",
                             r"total credits (?:in|of|for) semester {N}"]),
    ("courses_in_semester", [r"which courses are (?:offered )?in semester {N}",
                             r"(?:list )?(?:the )?courses in semester {N}",
                             r"what courses are offered in semester {N}"]),
    ("list_by_type", [r"(?:list|which are|what are) (?:all )?(?:the )?{T} courses"]),
    ("count_by_type", [r"how many {T} courses are there"]),
    ("list_by_credits", [r"which courses (?:have|carry) {N} credits",
                         r"list (?:all )?courses with {N} credits"]),
    ("policy_max_credits", [r"what is the maximum credits per semester",
                            r"what is the credit limit per semester"]),
    ("policy_rule", [r"what is the eligibility rule"]),
]
COMPILED = [(intent, [compile_template(t) for t in ts]) for intent, ts in TEMPLATES]


# ---------------------------------------------------------------- search procedures
def dfs_path(kb, src, target):
    """Depth-first search along 'requires' edges; returns one path src -> ... -> target or None."""
    stack, seen = [(src, [src])], set()
    while stack:
        node, path = stack.pop()
        if node == target and len(path) > 1:
            return path
        if node in seen:
            continue
        seen.add(node)
        for nxt in kb.objects(node, "requires"):
            stack.append((nxt, path + [nxt]))
    return None


def longest_chain(kb, course, memo=None):
    """Longest prerequisite chain (in edges) below `course`, with one witnessing path."""
    memo = {} if memo is None else memo
    if course in memo:
        return memo[course]
    best = (0, [course])
    for p in kb.objects(course, "requires"):
        d, path = longest_chain(kb, p, memo)
        if d + 1 > best[0]:
            best = (d + 1, [course] + path)
    memo[course] = best
    return best


def dfs_closure(kb, course):
    """Transitive prerequisites by plain graph search (used to cross-check forward chaining)."""
    out, stack = set(), list(kb.objects(course, "requires"))
    while stack:
        n = stack.pop()
        if n not in out:
            out.add(n)
            stack.extend(kb.objects(n, "requires"))
    return out


# ---------------------------------------------------------------- the QA engine
class QAEngine:
    def __init__(self, kb, entities):
        self.kb, self.linker = kb, EntityLinker(entities)

    # ------------- helpers
    def title(self, c):
        return self.kb.one(c, "title") or c

    def lab(self, c):
        return f"{c} ({self.title(c)})"

    def lab_list(self, cs):
        return ", ".join(self.lab(c) for c in cs) if cs else "none"

    def credits(self, c):
        return self.kb.one(c, "credits") or 0

    def sname(self, s):
        return self.kb.one(s, "name") or s

    # ------------- main entry
    def ask(self, question):
        slotted = self.linker.link(question)
        for intent, pats in COMPILED:
            for p in pats:
                m = p.match(slotted)
                if m:
                    return getattr(self, "h_" + intent)(**{k: v for k, v in m.groupdict().items() if v is not None},
                                                         _intent=intent)
        return Answer("not_understood", None,
                      "I could not map this question to any supported query template.", [], "none")

    # ------------- handlers: direct retrieval
    def h_instructor_of(self, c, _intent):
        f = self.kb.match(c, "taught_by", None)
        if not f:
            return Answer("no_answer", None, f"No instructor recorded for {c}.", [], _intent)
        return Answer("answered", f[0][2], f"{self.lab(c)} is taught by {f[0][2]}.",
                      self.kb.explain(f[0]), _intent)

    def h_credits_of(self, c, _intent):
        f = self.kb.match(c, "credits", None)
        if not f:
            return Answer("no_answer", None, f"No credit value recorded for {c}.", [], _intent)
        return Answer("answered", f[0][2], f"{self.lab(c)} carries {f[0][2]} credits.", self.kb.explain(f[0]), _intent)

    def h_semester_of(self, c, _intent):
        f = self.kb.match(c, "semester", None)
        if not f:
            return Answer("no_answer", None, f"No semester recorded for {c}.", [], _intent)
        return Answer("answered", f[0][2], f"{self.lab(c)} is offered in semester {f[0][2]}.",
                      self.kb.explain(f[0]), _intent)

    def h_room_of(self, c, _intent):
        f = self.kb.match(c, "room", None)
        if not f:
            return Answer("no_answer", None, f"No room recorded for {c}.", [], _intent)
        return Answer("answered", f[0][2], f"{self.lab(c)} is held in room {f[0][2]}.", self.kb.explain(f[0]), _intent)

    def h_type_of(self, c, _intent):
        f = self.kb.match(c, "course_type", None)
        if not f:
            return Answer("no_answer", None, f"No course type recorded for {c}.", [], _intent)
        return Answer("answered", f[0][2], f"{self.lab(c)} is a {f[0][2].lower()} course.", self.kb.explain(f[0]), _intent)

    def h_is_type(self, c, t, _intent):
        f = self.kb.match(c, "course_type", None)
        if not f:
            return Answer("no_answer", None, f"No course type recorded for {c}.", [], _intent)
        ok = f[0][2].lower() == t
        return Answer("answered", ok, f"{'Yes' if ok else 'No'}, {self.lab(c)} is a {f[0][2].lower()} course.",
                      self.kb.explain(f[0]), _intent)

    def h_prereq_direct(self, c, _intent):
        ps = self.kb.objects(c, "requires")
        txt = (f"{self.lab(c)} has no prerequisites." if not ps
               else f"The direct prerequisites of {self.lab(c)} are: {self.lab_list(ps)}.")
        return Answer("answered", ps, txt, [l for p in ps for l in self.kb.explain((c, "requires", p))], _intent)

    def h_prereq_all(self, c, _intent):
        ps = self.kb.objects(c, "requires_all")
        txt = (f"{self.lab(c)} has no prerequisites." if not ps
               else f"All (direct and indirect) prerequisites of {self.lab(c)}: {self.lab_list(ps)}.")
        tr = []
        for p in ps[:4]:
            tr += self.kb.explain((c, "requires_all", p), max_depth=2)
        return Answer("answered", ps, txt, tr, _intent)

    def h_unlocks_direct(self, c, _intent):
        cs = self.kb.subjects("requires", c)
        txt = (f"No course directly requires {self.lab(c)}." if not cs
               else f"Courses that directly require {self.lab(c)}: {self.lab_list(cs)}.")
        return Answer("answered", cs, txt, [l for x in cs for l in self.kb.explain((x, "requires", c))], _intent)

    def h_unlocks_all(self, c, _intent):
        cs = self.kb.objects(c, "unlocks_all")
        txt = (f"{self.lab(c)} does not lead to any further course." if not cs
               else f"{self.lab(c)} leads (directly or indirectly) to: {self.lab_list(cs)}.")
        tr = []
        for x in cs[:4]:
            tr += self.kb.explain((c, "unlocks_all", x), max_depth=2)
        return Answer("answered", cs, txt, tr, _intent)

    def h_courses_by_instructor(self, i, _intent):
        cs = self.kb.subjects("taught_by", i)
        if not cs:
            return Answer("no_answer", None, f"No courses recorded for {i}.", [], _intent)
        return Answer("answered", cs, f"{i} teaches: {self.lab_list(cs)}.",
                      [l for c in cs for l in self.kb.explain((c, 'taught_by', i))], _intent)

    def h_courses_in_semester(self, n, _intent):
        cs = self.kb.subjects("semester", int(n))
        if not cs:
            return Answer("no_answer", None, f"No courses are recorded for semester {n}.", [], _intent)
        return Answer("answered", cs, f"Semester {n} courses: {self.lab_list(cs)}.", [], _intent)

    def h_credits_in_semester(self, n, _intent):
        cs = self.kb.subjects("semester", int(n))
        if not cs:
            return Answer("no_answer", None, f"No courses are recorded for semester {n}.", [], _intent)
        tot = sum(self.credits(c) for c in cs)
        parts = " + ".join(f"{self.credits(c)}" for c in cs)
        return Answer("answered", tot, f"Semester {n} has {tot} credits in total ({parts}).",
                      [f"sum of credits over {len(cs)} courses: {', '.join(cs)}"], _intent)

    def h_list_by_type(self, t, _intent):
        cs = self.kb.subjects("course_type", t.capitalize())
        return Answer("answered", cs, f"{t.capitalize()} courses: {self.lab_list(cs)}.", [], _intent)

    def h_count_by_type(self, t, _intent):
        cs = self.kb.subjects("course_type", t.capitalize())
        return Answer("answered", len(cs), f"There are {len(cs)} {t} courses.", [", ".join(cs)], _intent)

    def h_list_by_credits(self, n, _intent):
        cs = self.kb.subjects("credits", int(n))
        if not cs:
            return Answer("no_answer", None, f"No course carries {n} credits.", [], _intent)
        return Answer("answered", cs, f"Courses with {n} credits: {self.lab_list(cs)}.", [], _intent)

    def h_completed_q(self, s, c, _intent):
        ok = self.kb.holds(s, "completed", c)
        return Answer("answered", ok, f"{'Yes' if ok else 'No'}, {self.sname(s)} has {'' if ok else 'not '}completed {self.lab(c)}.",
                      self.kb.explain((s, "completed", c)) if ok else [f"completed({s}, {c}) is not in the KB"], _intent)

    def h_policy_max_credits(self, _intent):
        f = self.kb.match("policy", "max_credits_per_semester", None)
        if not f:
            return Answer("no_answer", None, "No credit limit recorded.", [], _intent)
        return Answer("answered", f[0][2], f"The maximum is {f[0][2]} credits per semester.", self.kb.explain(f[0]), _intent)

    def h_policy_rule(self, _intent):
        f = self.kb.match("policy", "eligibility_rule", None)
        if not f:
            return Answer("no_answer", None, "No rule recorded.", [], _intent)
        return Answer("answered", f[0][2], f[0][2], self.kb.explain(f[0]), _intent)

    # ------------- handlers: inference / search
    def h_same_instructor(self, c, c2, _intent):
        ok = self.kb.holds(c, "same_instructor", c2)
        a, b = self.kb.one(c, "taught_by"), self.kb.one(c2, "taught_by")
        txt = (f"Yes, both are taught by {a}." if ok else f"No, {c} is taught by {a} and {c2} by {b}.")
        tr = self.kb.explain((c, "same_instructor", c2)) if ok else [f"taught_by({c}, {a})", f"taught_by({c2}, {b})"]
        return Answer("answered", ok, txt, tr, _intent)

    def h_is_prereq(self, c, c2, _intent, d=None):
        if d:                                                    # direct only
            ok = self.kb.holds(c2, "requires", c)
            tr = self.kb.explain((c2, "requires", c)) if ok else []
        else:
            ok = self.kb.holds(c2, "requires_all", c)
            path = dfs_path(self.kb, c2, c) if ok else None
            tr = (["search path: " + " requires ".join(path)] if path else []) + \
                 (self.kb.explain((c2, "requires_all", c), max_depth=2) if ok else [])
        txt = (f"Yes, {self.lab(c)} is a prerequisite of {self.lab(c2)}." if ok
               else f"No, {self.lab(c)} is not a prerequisite of {self.lab(c2)}.")
        return Answer("answered", ok, txt, tr, _intent)

    def h_chain_len(self, c, _intent):
        d, path = longest_chain(self.kb, c)
        txt = (f"{self.lab(c)} has no prerequisites (chain length 0)." if d == 0 else
               f"The longest prerequisite chain of {self.lab(c)} has length {d}: " + " requires ".join(path) + ".")
        return Answer("answered", d, txt, ["depth-first search with memoisation over 'requires' edges"], _intent)

    def h_eligible_q(self, s, c, _intent):
        if self.kb.holds(s, "completed", c):
            return Answer("answered", False, f"No, {self.sname(s)} has already completed {self.lab(c)}.",
                          [f"completed({s}, {c}) holds"], _intent)
        ok = self.kb.holds(s, "eligible_for", c)
        if ok:
            ps = self.kb.objects(c, "requires")
            tr = ["R7 eligible: course not completed and no direct prerequisite is missing"] + \
                 [f"completed({s}, {p}) holds" for p in ps]
            return Answer("answered", True, f"Yes, {self.sname(s)} is eligible for {self.lab(c)}.", tr, _intent)
        miss = self.kb.objects((s, c), "missing_direct")
        tr = [f"missing_direct({s}|{c}, {p})   [derived by R5]" for p in miss]
        return Answer("answered", False,
                      f"No, {self.sname(s)} is not eligible for {self.lab(c)}; missing direct prerequisites: {self.lab_list(miss)}.",
                      tr, _intent)

    def h_eligible_list(self, s, _intent):
        cs = self.kb.objects(s, "eligible_for")
        return Answer("answered", cs, f"{self.sname(s)} can take: {self.lab_list(cs)}.",
                      ["R7 applied to every course; negation-as-failure on completed/missing_direct"], _intent)

    def h_missing_direct(self, s, c, _intent):
        miss = self.kb.objects((s, c), "missing_direct")
        txt = (f"{self.sname(s)} is not missing any direct prerequisite of {self.lab(c)}." if not miss else
               f"{self.sname(s)} is missing these direct prerequisites of {self.lab(c)}: {self.lab_list(miss)}.")
        return Answer("answered", miss, txt, [f"missing_direct({s}|{c}, {p})" for p in miss], _intent)

    def h_missing_all(self, s, c, _intent):
        miss = self.kb.objects((s, c), "missing_all")
        txt = (f"{self.sname(s)} is not missing any prerequisite of {self.lab(c)}." if not miss else
               f"Before {self.lab(c)}, {self.sname(s)} still needs: {self.lab_list(miss)}.")
        tr = [f"requires_all({c}) minus completed({s}) = {', '.join(miss) or 'empty'}   [R6 missing-all]"]
        return Answer("answered", miss, txt, tr, _intent)

    def h_credits_remaining(self, s, c, _intent):
        if self.kb.holds(s, "completed", c):
            return Answer("answered", 0, f"{self.sname(s)} has already completed {self.lab(c)}.", [], _intent)
        miss = self.kb.objects((s, c), "missing_all")
        tot = sum(self.credits(m) for m in miss) + self.credits(c)
        parts = " + ".join(f"{m}:{self.credits(m)}" for m in miss + [c])
        return Answer("answered", tot,
                      f"{self.sname(s)} needs {tot} more credits to reach {self.lab(c)} ({parts}).",
                      ["missing_all courses plus the target course, credits summed"], _intent)
