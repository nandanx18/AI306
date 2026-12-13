"""
main.py - command-line interface for the Knowledge-Base Document QA system.

  python main.py                       interactive session on data/course_catalog.txt
  python main.py --doc my_catalog.txt  use another document written in the same block format
  python main.py --demo                run a scripted demonstration with explanations
  python main.py --stats               print knowledge-base statistics and exit
"""
import argparse
from parser import build_knowledge_base
from qa import QAEngine

DEMO = [
    "Who teaches Artificial Intelligence?",
    "What are all the prerequisites of Compiler Design?",
    "Which courses can Bharat Singh take now?",
    "Is Chitra Das eligible for Machine Learning?",
    "How many credits does Chitra Das still need to reach Compiler Design?",
    "Is Programming Fundamentals a prerequisite of Computer Vision?",
    "What is the fee for Data Structures?",
]


def show(ans, explain=True):
    print(f"  [{ans.status} | intent={ans.intent}]")
    print(f"  A: {ans.text}")
    if explain and ans.trace:
        print("  Why:")
        for line in ans.trace[:6]:
            print("    " + line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doc", default="data/course_catalog.txt")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--no-inference", action="store_true", help="disable forward chaining (ablation)")
    a = ap.parse_args()

    kb, ent, rep, fired = build_knowledge_base(a.doc, with_inference=not a.no_inference)
    print(f"Document: {a.doc}\nParsed  : {rep.summary()}")
    for e in rep.errors + rep.warnings:
        print("  !", e)
    print(f"KB      : {kb.n_base()} base facts + {kb.n_derived()} derived facts ({fired} rule firings)")
    if a.stats:
        return
    qa = QAEngine(kb, ent)
    if a.demo:
        for q in DEMO:
            print(f"\nQ: {q}")
            show(qa.ask(q))
        return
    print("\nAsk a question (type 'quit' to exit).")
    while True:
        try:
            q = input("\nQ: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "q"):
            break
        if q:
            show(qa.ask(q))


if __name__ == "__main__":
    main()
