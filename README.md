# Document Intelligence System

`python run.py` summarizes CNN/DailyMail articles, groups them by topic, and extracts keyphrases. The first run downloads the data and models. Results and ROUGE scores are written to `outputs/`.

## Problem

News and knowledge workflows need more than raw generation: stakeholders require **concise summaries**, **thematic grouping**, and **scannable keywords**, plus a defensible way to **measure quality** and **prioritize** documents. This system automates that stack for long-form articles with reference summaries, using modern pretrained NLP components rather than legacy seq2seq or notebook glue code.

## Architecture

| Layer | Role |
|--------|------|
| `pipeline/` | Loads CNN/DailyMail via HuggingFace `datasets`, normalizes text, applies official train/validation/test splits with deterministic subsampling caps. |
| `models/` | `SummarizationModel`: DistilBART (CNN-tuned) via `transformers`. `TopicModel`: `sentence-transformers` embeddings + `sklearn` KMeans **fit on train only**; assignments for held-out test documents are predictions only. |
| `evaluation/` | ROUGE-1/2/L (precision, recall, F1), fixed-seed qualitative samples, optional summary embedding diversity (cosine distance on random pairs). |
| `insights/` | Train-fitted TF–IDF keyphrases (no test leakage for IDF), structured records, heuristic importance score + `high_signal` flag + coarse `category` slug. |
| `configs/default.yaml` | Seeds, caps, model IDs, clustering size, ranking weights. |
| `run.py` | Orchestrates the full DAG (timing logs, optional parallel inference stages) and writes `summaries.json`, `topics.json`, `evaluation.json`. |

No notebooks, no Theano/Keras, no custom RNN cores, and no vendored pickle corpora.

## Data

- **Source:** `cnn_dailymail`, config `3.0.0`, loaded with `datasets.load_dataset` (cached under the HuggingFace cache directory on first fetch).
- **Fields:** `article` (input), `highlights` (reference summary string).
- **Splits:** Publisher-style `train` / `validation` / `test`. Topic clustering is **fitted only on a capped subset of train**; reported summarization metrics and per-document JSON are produced on a **capped subset of test** so evaluation is on held-out references.
- **Leakage controls:** KMeans and TF-IDF topic labels use **train** documents only. Summarization uses a frozen pretrained checkpoint (no fine-tuning on this split in the default run). Keyphrases are extracted per document without using test labels.

Reproducibility: fixed RNG seeds (NumPy, Python, PyTorch) and deterministic subsampling order via `datasets` shuffles with `seed` from config.

## Modeling

Use Python 3.11 or newer. Both bundled configurations load the same two approved checkpoints. `models/checkpoints.py` pins the Hub commits and verifies each file against SHA-256 before loading. DistilBART uses the upstream [safetensors conversion](https://huggingface.co/sshleifer/distilbart-cnn-12-6/discussions/29). Custom YAML can change generation and clustering settings. Changing either model requires updating its reviewed file list and revision in code.

Run the offline tests with `python -m unittest discover -s tests`. They cover the model loaders, pair sampling and document IDs.

- **Summarization:** `sshleifer/distilbart-cnn-12-6` — distilled BART fine-tuned for CNN/DailyMail-style news. Configurable beam width (`num_beams`), caps, and batch size; batched `generate` with per-document fallback on failures.
- **Topics:** `sentence-transformers/all-MiniLM-L6-v2` embeddings; KMeans (`n_clusters` in config). Cluster **human-readable labels** are top TF-IDF n-grams computed **within** each cluster on the training subset.
- **Keywords:** Per-document sparse TF–IDF terms (n-grams); vectorizer fit on the **train** subset only so inverse-document-frequency statistics never see evaluation articles.

## Evaluation

- **ROUGE:** `rouge-score` with stemmer; macro-averaged precision/recall/F1 for ROUGE-1, ROUGE-2, ROUGE-L over the evaluated test subset.
- **Qualitative:** Three random examples (seeded) with truncated reference and prediction in `evaluation.json`.
- **Diversity:** Mean pairwise cosine distance of summary embeddings (up to 500 different pairs, drawn without listing them all), reported under `summary_diversity`.

## Outputs

| File | Contents |
|------|-----------|
| `outputs/summaries.json` | List of records: `document_id`, `summary`, `topics` ( `topic_id` + `label_terms` ), `keywords`, ranking fields (`importance_score`, `high_signal`, `category`), `article_char_len`. |
| `outputs/topics.json` | Global topic catalog: `label_terms`, `train_support` per `topic_id`, embedding model id, documents used for fit. |
| `outputs/evaluation.json` | ROUGE aggregates, diversity stats, qualitative slice, dataset and model metadata. |

`document_id` is the split name plus the row number in the source split, such as `test_4711`. It names the same article for any seed or row cap. The committed example files predate this rule. Their numbers are positions in the sampled subset.

Run:

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
python run.py
```

Optional: `python run.py path\to\custom.yaml`. For a fast CPU smoke test: `python run.py configs\quick.yaml`.

**Hardware:** GPU accelerates summarization; CPU is supported but slower. Expect several minutes on CPU for hundreds of documents (embedding + generation + TF–IDF).

## Performance

- **Batched inference:** Sentence-transformer encodes use `performance.embedding_batch_size`. Summaries use `model.summary_batch_size`. Diversity uses `performance.diversity_encode_batch_size`.
- **Parallel stages:** When `performance.parallel_stages` is true and **either** the summarizer **or** the embedding encoder is not on CUDA, topic prediction, summarization, and keyword extraction run concurrently (three worker threads). If **both** stacks sit on CUDA, stages run **sequentially** to reduce GPU memory contention and nondeterministic throttling.
- **Keyword extraction:** After a single `TfidfVectorizer.fit` on train text, the sparse matrix is sliced and row-wise top-k extraction can use `performance.keyword_max_workers` (thread pool) when `eval` row count ≥ `min_rows_for_parallel_keywords`.
- **Cluster labels:** Per-cluster TF–IDF labeling can run in parallel via `performance.cluster_label_max_workers`.
- **Tuning:** Lower `model.num_beams` (e.g. 1–2) and `model.max_summary_tokens` for latency. Raise `summary_batch_size` on GPU if memory allows. On CPU-only boxes, parallel stages often improve wall-clock time; on single-GPU boxes, rely on larger batches instead.

Logging: set `performance.log_level` (e.g. `INFO`) for per-stage timings and batch/device metadata on stderr. Third-party `httpx` / `httpcore` loggers are capped at `WARNING` to keep runs readable.

## Limitations

- **Domain:** Models and metrics are news-specific; transfer to legal, clinical, or research PDFs requires new data, evaluation, and likely different summarization checkpoints.
- **Topics:** KMeans on sentence embeddings is a baseline; it does not yield hierarchical themes or calibrated probabilities.
- **Importance score:** Heuristic composite for routing demos—not learned from user feedback or downstream outcomes.
- **Cost:** First run downloads CNN/DailyMail and model weights; embedding and summarization scale roughly linearly with document count.
- **Summarization ceiling:** Zero-shot / checkpoint inference only in default config; no on-corpus fine-tuning, so ROUGE reflects generalization of DistilBART rather than an upper bound for this split.

## Repository layout

```
configs/       YAML configuration
data/          Reserved for local artifacts (empty by default)
evaluation/    ROUGE, diversity, qualitative reporting
insights/      Keyphrases, structured records, ranking
models/        Summarization and topic wrappers
outputs/       Generated JSON (created by run.py)
pipeline/      Dataset IO, cleaning, split helpers
run.py         CLI entrypoint
requirements.txt
```
