"""
parser.py - Document processing and Knowledge Base construction.

Input  : a semi-structured text document (blocks of 'KEY: value' lines).
Output : a populated KnowledgeBase (base facts + facts derived by forward chaining),
         an entity dictionary used by the query processor, and a validation report.

This is a deterministic, rule-based extractor: each line is split at the first colon and mapped to
a triple by a fixed schema table. No tokenisation, stemming, embeddings or language models are used.
"""
import re
from kb import KnowledgeBase, forward_chain, RULES

BLOCK_SCHEMAS = {
    "COURSE":  {"required": ["TITLE", "CREDITS", "SEMESTER", "TYPE", "INSTRUCTOR", "PREREQUISITES"],
                "optional": ["ROOM"]},
    "STUDENT": {"required": ["NAME", "COMPLETED"], "optional": []},
    "POLICY":  {"required": [], "optional": ["MAX_CREDITS_PER_SEMESTER", "PASS_MARK", "ELIGIBILITY_RULE"]},
}


class ParseReport:
    def __init__(self):
        self.blocks = {"COURSE": 0, "STUDENT": 0, "POLICY": 0}
        self.errors, self.warnings = [], []

    def summary(self):
        return (f"{self.blocks['COURSE']} courses, {self.blocks['STUDENT']} students, "
                f"{self.blocks['POLICY']} policy blocks; {len(self.errors)} errors, {len(self.warnings)} warnings")


def split_blocks(text):
    """Group lines into blocks: [(first_line_no, {KEY: (value, line_no)}), ...]"""
    blocks, cur, start = [], None, 0
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            if not line and cur:
                blocks.append((start, cur))
                cur = None
            continue
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key, val = key.strip().upper(), val.strip()
        if key in BLOCK_SCHEMAS:                       # a new block header
            if cur:
                blocks.append((start, cur))
            cur, start = {"_kind": (key, no), "_id": (val, no)}, no
        elif cur is not None:
            cur[key] = (val, no)
    if cur:
        blocks.append((start, cur))
    return blocks


def _split_list(value):
    return [] if value.lower() in ("none", "") else [v.strip() for v in value.split(",") if v.strip()]


def _has_cycle(kb, courses):
    state = {}

    def visit(c):
        if state.get(c) == 1:
            return True
        if state.get(c) == 2:
            return False
        state[c] = 1
        for p in kb.objects(c, "requires"):
            if visit(p):
                return True
        state[c] = 2
        return False
    return any(visit(c) for c in courses)


def build_knowledge_base(path, with_inference=True):
    text = open(path, encoding="utf-8").read()
    kb, rep = KnowledgeBase(), ParseReport()
    entities = {"course": {}, "student": {}, "instructor": {}}   # label -> id

    for _, blk in split_blocks(text):
        kind, kline = blk["_kind"]
        ident, iline = blk["_id"]
        schema = BLOCK_SCHEMAS[kind]
        rep.blocks[kind] += 1
        for req in schema["required"]:
            if req not in blk:
                rep.errors.append(f"line {kline}: {kind} {ident} is missing field {req}")
        for k in blk:
            if not k.startswith("_") and k not in schema["required"] + schema["optional"]:
                rep.warnings.append(f"line {blk[k][1]}: unknown field {k} in {kind} {ident} ignored")

        if kind == "COURSE":
            if kb.holds(ident, "type", "course"):
                rep.errors.append(f"line {kline}: duplicate course id {ident}")
                continue
            kb.add(ident, "type", "course", line=kline)
            for key, pred in (("TITLE", "title"), ("ROOM", "room"), ("TYPE", "course_type")):
                if key in blk:
                    kb.add(ident, pred, blk[key][0], line=blk[key][1])
            for key, pred in (("CREDITS", "credits"), ("SEMESTER", "semester")):
                if key in blk:
                    if blk[key][0].isdigit():
                        kb.add(ident, pred, int(blk[key][0]), line=blk[key][1])
                    else:
                        rep.errors.append(f"line {blk[key][1]}: {key} of {ident} must be an integer")
            if "INSTRUCTOR" in blk:
                kb.add(ident, "taught_by", blk["INSTRUCTOR"][0], line=blk["INSTRUCTOR"][1])
                kb.add(blk["INSTRUCTOR"][0], "type", "instructor", line=blk["INSTRUCTOR"][1])
            for p in _split_list(blk.get("PREREQUISITES", ("none", 0))[0]):
                kb.add(ident, "requires", p, line=blk["PREREQUISITES"][1])
            entities["course"][ident.lower()] = ident
            if "TITLE" in blk:
                entities["course"][blk["TITLE"][0].lower()] = ident

        elif kind == "STUDENT":
            kb.add(ident, "type", "student", line=kline)
            if "NAME" in blk:
                kb.add(ident, "name", blk["NAME"][0], line=blk["NAME"][1])
                entities["student"][blk["NAME"][0].lower()] = ident
                entities["student"][blk["NAME"][0].split()[0].lower()] = ident
            entities["student"][ident.lower()] = ident
            for c in _split_list(blk.get("COMPLETED", ("", 0))[0]):
                kb.add(ident, "completed", c, line=blk["COMPLETED"][1])

        elif kind == "POLICY":
            for key in ("MAX_CREDITS_PER_SEMESTER", "PASS_MARK", "ELIGIBILITY_RULE"):
                if key in blk:
                    v = blk[key][0]
                    kb.add("policy", key.lower(), int(v) if v.isdigit() else v, line=blk[key][1])

    # instructor entity labels: full name and name without the title (Dr./Prof.)
    for ins in kb.subjects("type", "instructor"):
        entities["instructor"][ins.lower()] = ins
        entities["instructor"][re.sub(r"^(dr|prof)\.?\s+", "", ins.lower())] = ins

    # referential-integrity checks
    courses = kb.subjects("type", "course")
    for f in kb.match(None, "requires", None):
        if f[2] not in courses:
            rep.errors.append(f"line {kb.source.get(f)}: {f[0]} requires unknown course {f[2]}")
    for f in kb.match(None, "completed", None):
        if f[2] not in courses:
            rep.errors.append(f"line {kb.source.get(f)}: {f[0]} completed unknown course {f[2]}")
    if _has_cycle(kb, courses):
        rep.errors.append("prerequisite graph contains a cycle")

    fired = forward_chain(kb, RULES) if with_inference else 0
    return kb, entities, rep, fired
