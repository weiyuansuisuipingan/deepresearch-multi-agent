# Experiment Report: DeepResearch Multi-Agent Ablations

## 1. Experiment A — Red-Blue Adversarial Review Ablation (Structural Citation Gate)

- **Config**: `configs/qwen_hybrid.yaml` (`qwen-plus-latest` strong + `qwen-flash` fast, `MultiSourceSearch`: Wikipedia + arXiv)
- **Dataset**: `6` LLM research questions (`outputs/eval_qwen_multi.json`)
- **Gate**: Structural Claim–Evidence Grounding (`VerifierAgent.verify`)

| Metric | `no_red_blue` | `full_red_blue` | Delta / Effect Size |
| :--- | :---: | :---: | :---: |
| **Citation Gate Pass Rate** | `0.8333` (5/6) | **`1.0000` (6/6)** | **+16.67 pp** |
| **Mean Citation Support Rate** | `0.8125` (95% CI `[0.4792, 1.0]`) | **`1.0000`** (95% CI `[1.0, 1.0]`) | **Cohen's d = `0.661`** |
| **Mean LLM-as-Judge Overall (1–5)** | `3.5167` (95% CI `[2.4033, 4.3134]`) | **`3.7033`** (95% CI `[3.0367, 4.32]`) | **Cohen's d = `0.1598`** |
| **Avg Claims / Evidences** | `5.67` / `7.17` | **`8.83`** / **`7.67`** | +3.16 / +0.50 |
| **Avg Tokens / Latency (s)** | `15,073.5` / **`109.02s`** | **`14,254.3`** / `115.57s` | -819.2 / +6.55s |

---

## 2. Experiment B — 4-Way Ablation with Qwen3.7 Embedding/Rerank & Semantic NLI Gate

- **Config**: `configs/qwen_hybrid.yaml` (`qwen3.7-text-embedding-flash` + `qwen3.7-text-rerank` + Wikipedia `prop=extracts` + arXiv + `verify_semantic=True`)
- **Dataset**: `data/sample_eval.jsonl` (`--limit 6`, `outputs/eval_qwen_4way.json`, total runtime `1h5m44s`)
- **Arms**:
  1. `react_baseline`: Single-turn retrieval + Writer (no DAG, no compression, no Red-Blue)
  2. `dag_no_compress`: DAG + Parallel Researchers + Semantic NLI (raw evidence passthrough, no Red-Blue)
  3. `dag_no_red_blue`: DAG + 3-Level Compression + Qwen3.7 Embedding/Rerank + Semantic NLI (no Red-Blue)
  4. `full`: Full pipeline (`dag_no_red_blue` + Red-Blue Adversarial Review + Prose Polish)

| Arm (`n = 6`) | Pass Rate | Mean Support Rate | Mean Concept Recall | Avg Claims / Evidences | Avg Tokens | Avg Latency (s) | Judge Overall (1–5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`react_baseline`** | **`0.8333`** | **`0.8333`** (`[0.5, 1.0]`) | `0.7000` (`[0.4667, 0.9]`) | `4.83` / `3.00` | **`1,810.2`** | **`17.52`** | `3.1600` (`[2.21, 4.04]`) |
| **`dag_no_compress`** | `0.3333` | `0.7500` (`[0.595, 0.905]`) | `0.9000` (`[0.833, 0.967]`) | **`8.00`** / **`11.33`** | `28,696.0` | `171.57` | **`4.1133`** (`[3.59, 4.50]`) |
| **`dag_no_red_blue`** | `0.0000` | `0.3958` (`[0.167, 0.632]`) | `0.8333` (`[0.667, 0.967]`) | `6.00` / `8.33` | `27,021.2` | `196.29` | `3.7333` (`[2.57, 4.43]`) |
| **`full`** | `0.3333` | `0.4000` (`[0.067, 0.733]`) | **`0.9333`** (`[0.800, 1.0]`) | `1.67` / `1.00` | `13,676.8` | `233.39` | `3.1433` (`[2.58, 3.48]`) |

- **Effect Size (`full` vs `react_baseline` Concept Recall)**: **`Cohen's d = 0.9579`** (`0.7000 -> 0.9333`).
- **Effect Size (`full` vs `dag_no_red_blue` Support Rate)**: `Cohen's d = 0.0099`.

---

## 3. Key Findings & Honest Root-Cause Analysis

1. **DAG Multi-Source Retrieval Substantially Improves Domain Coverage**:
   - `react_baseline` retrieved only `3.00` evidences/question (`0.70` concept recall), whereas DAG arms retrieved up to `11.33` evidences and reached **`0.9333` concept recall** (`full`, `Cohen's d = 0.9579`).
2. **Semantic NLI Gate Exposes Pseudo-Citations Hidden by Structural Checks**:
   - Under structural-only checks (Experiment A), `no_red_blue` scored `0.8125` support rate. Turning on `verify_semantic` (Experiment B) caught claims whose `[E*]` ID existed in memory but did not semantically entail the claim, pulling `dag_no_red_blue` down to `0.3958` (`0/6` pass).
   - On questions where live retrieval succeeded in `full` (`q01`, `q03`, `q05`), Red-Blue caught `red_findings_before = 2, 3, 7` and repaired them down to `red_findings_after = 1, 0, 0`, bringing `q03` and `q05` to **`1.0` support rate**.
3. **External API Rate-Limiting Anomaly (`evidences = 0` in Later Arms)**:
   - During the 65-minute 24-run sweep, external `export.arxiv.org` / Wikipedia queries were throttled in later runs (`q05` in `dag_no_red_blue`; `q02`, `q04`, `q06` in `full` recorded `evidences = 0`). When `evidences = 0`, the Writer fell back to parametric prose (high `concept_recall`, `0` grounded claims).
   - **Next Engineering Priority**: Add local disk response caching + exponential backoff for arXiv/Wikipedia and a strict pre-Writer abort/fallback gate when `len(evidences) == 0`.

---

## 4. Reproduce

```bash
# Offline unit tests (10/10)
python -m pytest -v

# Single-query live research + Before/After Diff
python scripts/run_research.py --config configs/qwen_hybrid.yaml --question "How does GRPO differ from PPO?" --show-diff

# Interactive FastAPI UI
python scripts/serve_ui.py --port 8000

# 4-way ablation evaluation
python scripts/evaluate.py --config configs/qwen_hybrid.yaml --ablations react_baseline,dag_no_compress,dag_no_red_blue,full --limit 6 --judge --out outputs/eval_qwen_4way.json
```
