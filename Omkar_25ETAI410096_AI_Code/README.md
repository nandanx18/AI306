# AI-Based Document Question Answering System (AID201A, Assignment 1)

Knowledge-base question answering **without NLP or RAG**: a structured document is parsed into a
triple-store Knowledge Base, rules are applied by forward chaining, and questions are answered by
retrieval, depth-first search and inference, each with a proof trace.

## Files
| File | Purpose |
|---|---|
| `data/course_catalog.txt` | Input document (simulated B.Tech CSE course catalog: 22 courses, 4 students, 1 policy) |
| `parser.py` | Document processing: block splitter, schema-driven extractor, validation, KB construction |
| `kb.py` | Triple store with indexes, forward-chaining rule engine (negation as failure, strata, provenance), rule base R1-R7 |
| `qa.py` | Question processing (normalise, entity link, template unification), handlers, DFS search, answer generation |
| `main.py` | Command-line interface |
| `test_set.py` | 63 evaluation questions with hand-derived gold answers |
| `evaluate.py` | Metrics, inference ablation, DFS-vs-rules consistency check, scalability test -> `results.json` |
| `make_figures.py`, `make_report.py` | Regenerate the six charts in `figs/` and the project report (`25ETAI410096_OMKAR_AI_REPORT.docx`) |

## Run (Python 3.9+, standard library only for the system)
```
python main.py --demo        # scripted demonstration with explanations
python main.py               # interactive questions
python main.py --stats       # KB statistics only
python main.py --no-inference  # ablation: forward chaining switched off
python evaluate.py           # reproduce all results (the 400-course scalability run takes ~30 s)
```
Figures and the report additionally need `matplotlib` and `python-docx`.

## Using another document
Write blocks separated by blank lines, each starting with `COURSE:`, `STUDENT:` or `POLICY:` followed by
`KEY: value` lines (see `data/course_catalog.txt`), then run `python main.py --doc your_file.txt`.
New block types need an entry in `BLOCK_SCHEMAS` (parser.py) and, for new questions, templates in `qa.py`.

## Example questions
- Who teaches Artificial Intelligence?
- What are all the prerequisites of Compiler Design?
- Which courses can Bharat Singh take now?
- Is Chitra Das eligible for Machine Learning?
- How many credits does Chitra Das still need to reach Compiler Design?
- Is Programming Fundamentals a prerequisite of Computer Vision?
- List all courses that depend on Data Structures.

## Known limitations
Questions must fit one of the 63 templates (27 intents); free-form paraphrases are refused (0/6 held-out).
Input documents must follow the block grammar. Naive forward chaining slows down on very large catalogs.

## Run the website with workspace file uploads
The website includes a **Choose file** control for `.txt` and `.md` documents that follow the block format above. Start the local server from this project folder:

```bash
python server.py
```

Open `http://127.0.0.1:8000` in your browser (do not open the HTML directly or use Live Server for the upload feature). Select a supported document in the **Knowledge base** tab and click **Upload to workspace**. The server saves a copy under `uploads/` in this project and loads its text into the knowledge base. Uploads are limited to 5 MB. The browser-only HTML cannot write directly into a VS Code workspace, so this small Python server handles the save operation.
