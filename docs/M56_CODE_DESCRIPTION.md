# Code description and reproduction

## Repository layout

| Path | Role |
|---|---|
| `swsn_m2/pipeline.py` | Official SNAP loading, count checks, EDA and sampling utilities |
| `m34.py` | Original four graph encodings, inverse decoder, graph normalization and M4 pilot/LLM evaluation |
| `m56.py` | M5 fixed-seed paired SNAP benchmark, neutral/verification prompts, synthetic stress checks, generation and summaries |
| `m56_analyze.py` | M4/M5 result validation, condition breakdown, direction-adaptive comparison, exact paired tests and plots |
| `notebooks/M5_M6_Results.ipynb` | Executed results review with data validation |
| `results/m34/` | Archived first iteration on RTX 3050; original files preserved |
| `results/m56/` | Question bank, original predictions, settings and derived tables |
| `figures/m56/` | Generated plots |
| `reports/` | Draft and final technical reports |
| `docs/M56_Kanban.md` | Team allocation and evidence |

## Run

From repository root with Python 3.12 (PowerShell or Linux):
```bash
python -m pip install -r requirements-m56.txt
python -m unittest discover -s tests -v
python m56.py --mode check --out results/m56_check
python m56.py --mode llm --device cpu --batch-size 8 --out results/m56_reproduction
python m56_analyze.py --results-dir results/m56_reproduction --figures-dir figures/m56_reproduction
```
Run the checks without LLM inference using `--mode check`. The LLM command downloads SNAP and Qwen weights if missing. For a local CUDA-enabled installation use `--device cuda --batch-size 1` to reduce memory consumption; its latency and precision are not directly comparable to the CPU run. Use `--model /path/to/local/model` for a cached model. Existing M5 result files are overwritten only in the specified output directory: use `--out results/m56_reproduction` if a separate run is desired. Analysis defaults to archived results; `--results-dir` and `--figures-dir` select separate reproduction outputs. The default Qwen repository revision is pinned to the recorded revision; external local models remain the caller’s responsibility. The archive-only test requires no model download or raw SNAP files. Re-run in a separate directory to preserve the archive.

## Data and evaluation

The official raw Facebook and Email-Eu-core files are downloaded into `data/raw/`; they are not committed. For graph QA, loops are removed and nodes remapped to contiguous sorted integer IDs. A seed-controlled BFS on the weak/undirected graph identifies local neighborhoods; the original induced graph retains direction. Two examples per network and size (12, 25) produce eight distinct subgraphs, four queries each with balanced labels. Every question is paired across four representations and two prompt conditions. The question bank includes exact prompts and labels. An inverse decoder checks every encoding against its graph's node and edge sets. Sixty synthetic graphs (four families, three sizes, five seeds) test cost and exact reconstruction separately.

Pretrained Qwen2.5-0.5B-Instruct receives chat-formatted input, greedy generation, maximum five output tokens and a strict yes/no parser; invalid predictions count as errors. CPU bfloat16 was used for iteration two; timing is wall-clock duration divided by batch size, not isolated question latency. Input length is measured without padding using the actual model tokenizer. A direction-adaptive rule (compact for undirected graphs, standard adjacency for directed graphs) is evaluated by selecting corresponding paired predictions, not by running an additional model.

## Outputs and checks

`llm_predictions.csv` is the source of truth. `llm_predictions_partial.csv` is updated after batches and is not valid evidence of a complete benchmark. `run_config.json` captures model settings, software and raw data hashes. `llm_summary.csv`, dataset/size/label breakdowns, `final_comparison.csv` and `paired_tests.csv` are derived, not hand-entered. Analysis validates 256 condition rows, matching ground truth, balanced labels and unique keys. An exact two-sided binomial test on discordant pairs is descriptive (queries clustered within graphs, multiple comparisons not adjusted). No training or fine-tuning takes place in the Qwen runs. 



## Size-scaling extension (50 and 100 nodes)

The additional benchmark repeats the paired protocol at 50 and 100 nodes: eight new real subgraphs, 32 balanced questions, four encodings and two prompt styles (256 additional predictions). The two M5 archives therefore contain 512 generated responses, 64 individual questions and 64/64 perfect real representation round trips. The 240 synthetic reconstruction checks are unchanged. Do not conflate the original 12/25-node results with the scaling set.

- `m56_scale.py`: independent sampling, question construction, uncached inference, checks and result aggregation.
- `m56_scale_cached.py`: recorded CPU bfloat16 implementation that reuses each graph/encoding group's exact common token prefix. Each individual prompt's remaining suffix and greedy generation use its complete context; no truncation. Three cached/uncached smoke-test outputs matched; timing is not comparable with the core run.
- `results/m56_scaling/`: raw predictions, compressed full prompt bank, semantic checks, configuration, size/dataset-specific summaries.
- `notebooks/M5_M6_Scaling_Results.ipynb`: executed archive verification and comparisons.
- `figures/m56_scaling/scaling_neutral.png`: measured scaling results.

Run the recorded implementation from the repository root (CPU, substantial memory/time for the largest prompts):

```bash
python m56_scale_cached.py --out results/scaling_reproduction
```

The directly evaluated uncached alternative is `python m56_scale.py --device cpu --batch-size 1 --out results/scaling_uncached`. Use fresh output directories. The archive-only test validates the 256 new predictions independently of the original archive and requires no model download. Full prompt tokens are counted before any padding/cache reuse; generation is limited to five tokens. Accuracy results are descriptive; the sampling and model limitations remain.
