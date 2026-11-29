# M5/M6 final acceptance check

The completed project was independently checked from a fresh clone of the public repository on 27 November 2026.

| Rubric requirement | Evidence |
|---|---|
| M5 second iteration | [256 archived Qwen predictions](../results/m56/llm_predictions.csv), [run configuration](../results/m56/run_config.json), [condition summary](../results/m56/llm_summary.csv) |
| M5 presentation | [Combined presentation](../reports/SWSN_M5_M6_Final_Presentation.pptx) and [PDF](../reports/SWSN_M5_M6_Final_Presentation.pdf) |
| M5 draft report | [Draft technical report](../reports/M5_Draft_Technical_Report.pdf) (introduction, related work, datasets, method, setup, results, conclusions, sources and figures) |
| M5 management | [Kanban](M56_Kanban.md) and [PDF](../reports/SWSN_M5_M6_Kanban.pdf) |
| M6 final presentation | Same combined 15-slide deck with [speaking notes](../reports/SWSN_M5_M6_Speaking_Script.pdf); slide 10 compares accuracy and mean prompt tokens for every encoding and the direction-adaptive rule under both prompts. |
| M6 final technical report | [Eight-page final report](../reports/M6_Final_Technical_Report.pdf) with references, tables, pipeline diagram, experimental figures and limitations |
| M6 final code | [Experiment](../m56.py), [analysis](../m56_analyze.py), [requirements](../requirements-m56.txt), [code description](M56_CODE_DESCRIPTION.md), [executed notebook](../notebooks/M5_M6_Results.ipynb) |
| Reproduction | [Offline tests](../tests/test_m56_archive.py) plus fixed-seed graph sampling, model revision, raw SNAP hashes and documented commands |
| M5 and M6 forms | [Completed two-page form](../reports/SWSN_M5_M6_Completed_Forms.pdf); instructor scoring fields deliberately blank |

## Observed verification

- Fresh-clone test: official SNAP counts verified (4,039 / 88,234 and 1,005 / 25,571).
- `m56.py --mode check`: regenerated 256 prompt rows, 32 exact SNAP encoding records and 240 exact synthetic encoding records. All three CSV tables matched their archived counterparts.
- Raw SHA-256 hashes matched the archived run configuration.
- All 256 prediction rows joined exactly to the regenerated question bank with matching question, graph, endpoints, encoding, prompt condition and truth.
- `m56_analyze.py`: regenerated the original final comparison and paired tests. The neutral direction-adaptive rule produces 18/32 correct (the same question-level correctness as neutral adjacency) while using 570.59375 rather than 726.84375 mean input tokens.
- `python -m unittest discover -s tests -v`: 3 tests passed.
- The original complete 256-response inference was executed with Qwen2.5-0.5B-Instruct on CPU in bfloat16. The fresh-clone audit reran data preparation and result analysis, not the entire LLM inference.
- Presentation and report PDFs were visually inspected; slide package integrity and layout checks passed.

The accuracy result remains descriptive; this small sample does not establish general reasoning improvements. The instructor must confirm acceptance of the early combined presentation, record submission and assign marks. Neither attendance exemption nor a grade is represented as already approved.
