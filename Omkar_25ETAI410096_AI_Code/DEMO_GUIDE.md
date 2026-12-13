# Live demo guide — AI-Based Document Question Answering System
Omkar · 25ETAI410096 · AID201A Artificial Intelligence · 2026–27

## Before you go in (5 minutes)
1. Unzip `AID201A_Assignment1_Code.zip` to a folder on the laptop you will present from, for example `Desktop\AID201A_Assignment1_Code`.
2. Check Python is installed: open a terminal in that folder and run `python --version` (on Mac/Linux `python3 --version`). Any version from 3.9 up works. No packages need installing.
3. Run `python main.py --stats` once. You should see `22 courses, 4 students, 1 policy blocks; 0 errors` and `228 base facts + 408 derived facts`. If that works, everything works.
4. Open `data/course_catalog.txt` in a text editor and keep it on screen.
5. Optional: have the website open as a backup (`Course_Catalog_QA_website.html`, double-click). It needs no Python and shows the same answers.

If the command is `python3` on your machine, use `python3` everywhere below.

## Demo order (about 8 minutes)

**1. Show the input (30 s).** Show `data/course_catalog.txt`. Say: "This is the document. It has 22 course blocks, 4 student blocks and a policy block. Each line is KEY: value."

**2. Build the knowledge base (1 min).** Run `python main.py --stats`.
Say: "The parser turned the document into 228 facts. Eight rules then derived 408 more by forward chaining. Validation found 0 errors."

**3. Ask questions (4 min).** Run `python main.py` and type these one at a time:

| Type this | What to point out |
|---|---|
| `Who teaches Artificial Intelligence?` | Direct lookup. The line under "Why" cites document line 73. |
| `What are all the prerequisites of Compiler Design?` | Nine courses found by the transitive-closure rules. The "Why" shows the derivation. |
| `Is Chitra Das eligible for Machine Learning?` | **No**, and it names the missing courses. This is negation as failure (rules R5 and R7). |
| `Which courses can Bharat Singh take now?` | Rule R7 applied to every course. |
| `How many credits does Chitra Das still need to reach Compiler Design?` | Answer 21. It combines rule R6 with a sum. |
| `Is Programming Fundamentals a prerequisite of Computer Vision?` | Shows the depth-first search path AID302 → AID301 → AID202 → AID201A → CSE102 → CSE101. |
| `What is the fee for Data Structures?` | It **refuses**. Say: "The fee is not in the document, so the system will not guess." |

Type `quit` to leave.

**4. Prove the rules matter (1 min).** Run `python main.py --no-inference` and ask the first three questions again.
Without inference you get: "Compiler Design has no prerequisites", "missing direct prerequisites: none" and "Bharat Singh can take: none". These are wrong. Say: "Without the rules the system cannot reason, which is why in-scope accuracy falls from 1.00 to 0.68."

**5. Edit the document live (1 min, optional but impressive).** In `course_catalog.txt` change `PREREQUISITES: CSE102, MAT102` (course CSE201) to `PREREQUISITES: CSE102, MAT999`. Run `python main.py --stats`. It reports `CSE201 requires unknown course MAT999`. Undo the change afterwards.

**6. Run the evaluation (1 min).** Run `python evaluate.py` (the last part takes about 30 seconds because it times larger catalogs). Say: "63 test questions with hand-made gold answers. 50 of 50 in-scope are exact, 7 of 7 unanswerable questions are refused, and the 6 paraphrases I wrote outside the templates were all refused."

## Questions she may ask

**Is this NLP?** No. The question is lower-cased, names are replaced by slots using a dictionary built from the document itself, and the result is matched against 63 fixed patterns. There is no tokenizer, stemmer, tagger, language model, embedding or retrieval step. Section 4 of the report explains this.

**Why can't it understand any question?** By design. It only answers question forms it has templates for, and refuses everything else instead of guessing. The report states that 0 of 6 held-out paraphrases were answered, and the fix (more templates or an alias list) is listed under Future Enhancements.

**What is forward chaining?** Start with the known facts, apply every rule that matches, add the new facts, and repeat until nothing new appears. Here that stops after 408 new facts.

**What is negation as failure?** "Not completed" means "not found in the student's record". It assumes the record is complete (closed-world assumption), which the report lists as a limitation.

**Why two strata?** Rule R7 uses `not missing_direct`, and `missing_direct` is itself derived by R5. R5 must finish first, so R7 runs in a second pass.

**How do you know the answers are correct?** Gold answers were worked out by hand from the document. As a second check, the rule-derived prerequisite closure was compared with a plain depth-first search for all 22 courses, and they agree.

**Where does the data come from?** It is a simulated catalog with fictional students, because real student records cannot be used.

**What would you improve?** More query templates, faster (semi-naive) forward chaining for large catalogs, and more document types.

## If something goes wrong
- `python` not found: use `python3`, or install Python from python.org and reopen the terminal.
- Wrong folder: the terminal must be inside the unzipped folder, where `main.py` is. Run `dir` (Windows) or `ls` (Mac/Linux) to check.
- A question gets "could not map": use the exact forms in the table above.
- Anything fails completely: open `Course_Catalog_QA_website.html` and use the same questions on the Ask tab.
