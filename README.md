# Talk Like a Graph — Final project (M1–M6)

**Course:** Semantic Web and Social Networks  
**Team:** Ozan Polat and Baris Surmelioglu  
**Status:** M5/M6 combined final deliverables updated with the 50/100-node scaling extension, 30 November 2026. Instructor submission and assessment remain separate.

This project evaluates four lossless graph-to-text encodings and two prompt styles on direct edge-existence queries using Qwen2.5-0.5B-Instruct. It includes the M2 exploratory analysis, M3 preprocessing, 96 M4 predictions and 512 M5 predictions (256 core + 256 scaling); M6 documents the final direction-aware trade-off. See the combined final deliverables below.

**Quick final delivery links:** [Presentation (PowerPoint)](reports/SWSN_M5_M6_Final_Presentation.pptx) · [Draft report](reports/M5_Draft_Technical_Report.pdf) · [Final report](reports/M6_Final_Technical_Report.pdf) · [Completed forms](reports/SWSN_M5_M6_Completed_Forms.pdf) · [Kanban PDF](reports/SWSN_M5_M6_Kanban.pdf) · [Code description](docs/M56_CODE_DESCRIPTION.md).

## Milestone 2 background

## Datasets

| Dataset | Nodes | Edges | Type | Source |
|---|---:|---:|---|---|
| Facebook Social Circles | 4,039 | 88,234 | Undirected | [Stanford SNAP](https://snap.stanford.edu/data/egonets-Facebook.html) |
| Email-Eu-core | 1,005 | 25,571 | Directed | [Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core.html) |
| Erdős–Rényi (ER) | 300 | 1,613 | Undirected | NetworkX |
| Barabási–Albert (BA) | 300 | 891 | Undirected | NetworkX |
| Stochastic Block Model (SBM) | 300 | 2,290 | Undirected | NetworkX |

The synthetic graphs use a fixed random seed (**2026**). Email-Eu-core has **642 self-loops**, which are retained in the raw EDA, and **42 anonymized department labels**.

## Files

- `notebooks/M2_Exploratory_Data_Analysis.ipynb` — executed EDA notebook with four embedded figures and numerical results.
- `run_m2.py`, `swsn_m2/` — data download, analysis, plots and PDF report generator.
- `reports/M2_EDA_Report.pdf` — two-page English PDF report with EDA findings and graphs.
- `results/metrics_from_team_run.csv` — metrics from our run using the real SNAP datasets.
- `requirements.txt` — Python dependencies.

The repository includes a **two-page PDF report**. Re-running the Python pipeline also generates a fresh PDF at `reports/M2_EDA_Report_FINAL.pdf`.

## How to run

With **Python 3.12+**, open a terminal in the repository folder and run:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_m2.py
```

The script downloads the two Stanford SNAP datasets and the email department labels on its first run (internet required). When datasets are already in `data/raw/`, run:

```powershell
.\.venv\Scripts\python.exe run_m2.py --no-download
```

Outputs:
- `reports/M2_EDA_Report_FINAL.pdf` — two-page EDA report
- `outputs/real/metrics.csv` — network statistics
- `outputs/real/figures/` — network plots
- `outputs/real/llm_inputs/` — sampled subgraphs and reference questions for later milestones

To save plots in the Jupyter notebook itself after the datasets have been downloaded:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace .\notebooks\M2_Exploratory_Data_Analysis.ipynb --ExecutePreprocessor.timeout=300
```

## Notes

- Directed email ties and undirected Facebook friendships are different types of edges. Comparisons are descriptive.
- The 60 sampled subgraphs and 60 reference questions are for future experiments, **not LLM predictions**.
- Local-neighborhood sampling can favor dense regions; later experiments should use multiple seeds.
- Raw datasets are downloaded from Stanford rather than committed to this repository.

## References

1. Fatemi et al. (ICLR 2024), [*Talk Like a Graph: Encoding Graphs for Large Language Models*](https://arxiv.org/abs/2310.04560).
2. McAuley & Leskovec (NeurIPS 2012), [*Learning to Discover Social Circles in Ego Networks*](https://snap.stanford.edu/data/egonets-Facebook.html).
3. Yin et al. (KDD 2017), [*Local Higher-order Graph Clustering*](https://snap.stanford.edu/data/email-Eu-core.html).

## Milestones 3–4 (updated 19 November 2026)

- [Tools, preprocessing and experiment instructions](docs/M34_README.md)
- [Real SNAP / Qwen results and limitations](results/m34/LLM_Results.md)
- [Project management](docs/M34_Kanban.md)

The initial real LLM experiment is completed: 24 paired questions per encoding, 96 predictions; compact adjacency reduces mean prompt tokens by 20.68% relative to standard adjacency. See the results note for accuracy and latency caveats.

## Milestones 5–6 — combined final delivery (27 November 2026)

The second iteration has been completed and archived: **64 balanced, paired SNAP questions × 4 encodings × 2 prompts = 512 real Qwen responses** across the core 12/25-node run (256) and the additional 50/100-node scaling run (256). Sixteen local subgraphs across Facebook and Email-Eu-core cover four sizes, with two graphs per dataset and size. The synthetic stress test verifies 240/240 exact graph round trips; 64/64 SNAP encodings also passed.

### Core experiment outcomes (12/25 nodes)

- M4 compact: 14/24 correct, 946 mean input tokens; adjacency: 13/24 correct, 1,193 tokens.
- M5 neutral compact: 17/32 correct, 577 mean tokens; standard adjacency: 18/32, 727 tokens.
- Direction-adaptive neutral rule (compact on Facebook, adjacency on Email): 18/32, 571 tokens, **21.5% fewer tokens with identical correctness** relative to adjacency on the same questions.
- Neutral prompts showed strong yes bias; verification changed answer frequencies but did not reliably improve accuracy. The study does not establish an LLM reasoning improvement or generalization beyond this small test.

### Scaling outcomes (50 and 100 nodes)

| Graph size | Standard adjacency (neutral) | Direction-adaptive (neutral) | Mean token saving |
|---|---:|---:|---:|
| 50 | 6/16; 4,010.75 tokens | 6/16; 2,778.75 tokens | 30.7% |
| 100 | 9/16; 13,460.625 tokens | 9/16; 9,116.375 tokens | 32.3% |

Verification prompts also yielded equal accuracy for adaptive and adjacency (8/16 at each size); see the complete [size-specific comparison](results/m56_scaling/comparison_by_size.csv) for all four encodings and the derived adaptive rule under both prompt styles. The scaling sample shows token savings with equal observed correctness relative to adjacency, not a general accuracy guarantee. The 50-node neutral accuracy is below the balanced 50% constant-answer baseline; at 100 nodes, always-compact is essentially tied with adaptive in both cost and correctness. The largest full prompt was 29,225 tokens; no truncation. The recorded extension reused exact token prefixes on CPU bfloat16; timing is not directly comparable to M4 or core M5.

### Deliverables and reproduction

- [M5 draft technical report](reports/M5_Draft_Technical_Report.pdf)
- [M6 final technical report](reports/M6_Final_Technical_Report.pdf)
- [Combined final presentation](reports/SWSN_M5_M6_Final_Presentation.pdf)
- [Code description and reproduction instructions](docs/M56_CODE_DESCRIPTION.md)
- [Executed core results notebook](notebooks/M5_M6_Results.ipynb) and [executed scaling notebook](notebooks/M5_M6_Scaling_Results.ipynb)
- [Kanban](docs/M56_Kanban.md)
- [Scaling predictions](results/m56_scaling/llm_predictions.csv), [complete comparisons](results/m56_scaling/comparison_by_size.csv), [configuration](results/m56_scaling/run_config.json), [full compressed question bank](results/m56_scaling/question_bank.csv.gz)
- [Raw core second-iteration predictions](results/m56/llm_predictions.csv), [final comparison](results/m56/final_comparison.csv), [configuration](results/m56/run_config.json)

```bash
python -m pip install -r requirements-m56.txt
python -m unittest discover -s tests -v
python m56.py --mode check --out results/m56_check
python m56.py --mode llm --device cpu --batch-size 8 --out results/m56_reproduction
python m56_analyze.py --results-dir results/m56_reproduction --figures-dir figures/m56_reproduction
python m56_scale_cached.py --out results/scaling_reproduction
```

M5 CPU bfloat16 batch timing is not directly comparable to M4 RTX 3050 timing. The original M4 data are preserved. Raw SNAP archives and Qwen weights are downloaded, not included. See the code description for safe reproduction in a separate output directory.


**Archive-only verification (no model download):** run `python -m unittest discover -s tests -v` then `python m56_analyze.py` to verify both 256-row archives and regenerate the core tables and plots. The reproduction commands above preserve original inference evidence.

