#!/usr/bin/env python3
"""
End-to-end document intelligence pipeline: CNN/DailyMail → summaries, topics, metrics, JSON artifacts.
Run from repository root: python run.py [optional/path/to/config.yaml]
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import compute_diversity, compute_rouge, finished_summaries, qualitative_examples
from insights.generator import build_records, extract_keywords
from insights.ranking import add_decision_fields
from models.checkpoints import EMBEDDER, SUMMARIZER, require_model
from models.summarizer import SummarizationModel
from models.topics import TopicModel
from pipeline.dataset import load_cnn_dailymail
from pipeline.preprocess import article_to_single_string, reference_summary_to_string
from pipeline.split import prepare_splits

logger = logging.getLogger("doc_intel")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("Config must be a mapping at top level.")
    require_model(data["model"]["summarization_model"], SUMMARIZER)
    require_model(data["model"]["embedding_model"], EMBEDDER)
    return data


def configure_logging(level_name: str) -> None:
    level = getattr(logging, str(level_name).upper(), logging.INFO)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    else:
        logging.getLogger().setLevel(level)
    # HuggingFace / HTTP stacks are chatty at INFO during cache checks
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def perf_section(cfg: dict) -> dict:
    return cfg.get("performance") or {}


def should_parallel_stages(
    summarizer: SummarizationModel,
    topic_model: TopicModel,
    enabled: bool,
) -> bool:
    """
    Overlap topic prediction, summarization, and keyword extraction only when
    both heavy neural stacks are not competing for the same GPU.
    """
    if not enabled:
        return False
    sum_cuda = summarizer.device.type == "cuda"
    st_cuda = topic_model.encoder_on_cuda()
    if sum_cuda and st_cuda:
        logger.info(
            "parallel_stages disabled: summarizer and encoder both on CUDA (throughput vs OOM tradeoff)."
        )
        return False
    return True


def main() -> None:
    t_total0 = time.perf_counter()
    cfg_path = ROOT / "configs" / "default.yaml"
    if len(sys.argv) > 1:
        cfg_path = Path(sys.argv[1]).expanduser().resolve()
    cfg = load_config(cfg_path)
    seed = int(cfg["seed"])
    pcfg = perf_section(cfg)
    configure_logging(str(pcfg.get("log_level", "INFO")))

    set_seed(seed)

    out_dir = ROOT / cfg["outputs"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ds = load_cnn_dailymail(
        name=str(cfg["dataset"]["name"]),
        config=str(cfg["dataset"]["config"]),
    )

    train_fit, _val, test_eval = prepare_splits(
        ds,
        max_train_for_topic_fit=int(cfg["data"]["max_train_for_topic_fit"]),
        max_eval_samples=int(cfg["data"]["max_eval_samples"]),
        seed=seed,
    )

    min_chars = int(cfg["data"]["min_article_chars"])
    train_fit = train_fit.filter(lambda row: len(row["article"]) >= min_chars)
    test_eval = test_eval.filter(lambda row: len(row["article"]) >= min_chars)

    train_texts = [article_to_single_string(a) for a in train_fit["article"]]
    eval_articles = [article_to_single_string(a) for a in test_eval["article"]]
    eval_refs = [reference_summary_to_string(h) for h in test_eval["highlights"]]
    doc_ids = list(test_eval["document_id"])
    logger.info(
        "data_ready train=%s eval=%s seconds=%.2f",
        len(train_texts),
        len(eval_articles),
        time.perf_counter() - t0,
    )

    if not train_texts:
        raise RuntimeError("No training documents after filtering; relax min_article_chars or increase cap.")
    if not eval_articles:
        raise RuntimeError("No evaluation documents after filtering.")

    tcfg = cfg["topics"]
    emb_bs = int(pcfg.get("embedding_batch_size", 64))
    show_enc = bool(pcfg.get("show_encoder_progress", False))
    cluster_kw_workers = int(pcfg.get("cluster_label_max_workers", 1))

    t0 = time.perf_counter()
    topic_model = TopicModel(
        embedding_model=str(cfg["model"]["embedding_model"]),
        n_clusters=int(tcfg["n_clusters"]),
        random_state=int(tcfg.get("random_state", seed)),
        max_features_label=int(tcfg["max_features_label"]),
    )
    train_lab = topic_model.fit(
        train_texts,
        batch_size=emb_bs,
        show_progress_bar=show_enc,
    )
    topic_labels = topic_model.cluster_keyword_labels(
        train_texts,
        train_lab,
        max_workers=cluster_kw_workers,
    )
    train_cluster_sizes = {c: int(np.sum(train_lab == c)) for c in range(topic_model.n_clusters)}
    logger.info(
        "topic_fit clusters=%s emb_batch=%s label_workers=%s seconds=%.2f",
        topic_model.n_clusters,
        emb_bs,
        cluster_kw_workers,
        time.perf_counter() - t0,
    )

    mcfg = cfg["model"]
    summarizer = SummarizationModel(
        model_name=str(mcfg["summarization_model"]),
        max_input_tokens=int(mcfg["max_input_tokens"]),
        max_summary_tokens=int(mcfg["max_summary_tokens"]),
        batch_size=int(mcfg["summary_batch_size"]),
        torch_dtype=str(mcfg.get("torch_dtype", "float32")),
        num_beams=int(mcfg.get("num_beams", 2)),
        min_summary_tokens=int(mcfg.get("min_summary_tokens", 12)),
        length_penalty=float(mcfg.get("length_penalty", 1.0)),
        no_repeat_ngram_size=int(mcfg.get("no_repeat_ngram_size", 3)),
    )
    logger.info(
        "summarizer_ready device=%s batch=%s beams=%s max_in=%s max_out=%s",
        summarizer.device,
        summarizer.batch_size,
        summarizer.num_beams,
        summarizer.max_input_tokens,
        summarizer.max_summary_tokens,
    )

    kwcfg = cfg["keywords"]
    ng = kwcfg["keyphrase_ngram_range"]
    ngram_range = (int(ng[0]), int(ng[1]))
    kw_max_workers = int(pcfg.get("keyword_max_workers", 1))
    kw_min_parallel = int(pcfg.get("min_rows_for_parallel_keywords", 48))
    kw_max_features = int(kwcfg.get("max_features", 60_000))

    parallel = should_parallel_stages(
        summarizer,
        topic_model,
        bool(pcfg.get("parallel_stages", True)),
    )

    t_inf0 = time.perf_counter()
    if parallel:
        logger.info(
            "inference_parallel eval_docs=%s keyword_workers=%s",
            len(eval_articles),
            kw_max_workers,
        )

        def do_predict() -> np.ndarray:
            return topic_model.predict(
                eval_articles,
                batch_size=emb_bs,
                show_progress_bar=show_enc,
            )

        def do_summarize() -> list[str]:
            return summarizer.summarize_batch(eval_articles)

        def do_keywords() -> list[list[str]]:
            return extract_keywords(
                train_texts,
                eval_articles,
                top_n=int(kwcfg["top_n"]),
                ngram_range=ngram_range,
                max_features=kw_max_features,
                max_workers=kw_max_workers,
                min_rows_for_parallel=kw_min_parallel,
            )

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_pred = pool.submit(do_predict)
            f_sum = pool.submit(do_summarize)
            f_kw = pool.submit(do_keywords)
            eval_topic_ids = f_pred.result()
            summaries = f_sum.result()
            keywords = f_kw.result()
    else:
        logger.info("inference_sequential eval_docs=%s", len(eval_articles))
        eval_topic_ids = topic_model.predict(
            eval_articles,
            batch_size=emb_bs,
            show_progress_bar=show_enc,
        )
        summaries = summarizer.summarize_batch(eval_articles)
        keywords = extract_keywords(
            train_texts,
            eval_articles,
            top_n=int(kwcfg["top_n"]),
            ngram_range=ngram_range,
            max_features=kw_max_features,
            max_workers=kw_max_workers,
            min_rows_for_parallel=kw_min_parallel,
        )

    topic_id_list = [int(x) for x in eval_topic_ids.tolist()]
    logger.info(
        "inference_done seconds=%.2f summaries=%s",
        time.perf_counter() - t_inf0,
        len(summaries),
    )

    records = build_records(
        doc_ids,
        eval_articles,
        summaries,
        topic_id_list,
        topic_labels,
        keywords,
    )

    rcfg = cfg["ranking"]
    records = add_decision_fields(
        records,
        keyword_weight=float(rcfg["keyword_weight"]),
        compression_weight=float(rcfg["compression_weight"]),
        length_weight=float(rcfg["length_weight"]),
        topic_rarity_weight=float(rcfg["topic_rarity_weight"]),
        high_signal_percentile=float(rcfg["high_signal_percentile"]),
    )

    t_eval0 = time.perf_counter()
    scored, scored_refs, scored_ids, failed_ids = finished_summaries(summaries, eval_refs, doc_ids)
    if failed_ids:
        logger.warning("%s of %s documents have no summary and are not scored", len(failed_ids), len(summaries))
    rouge_scores = compute_rouge(scored, scored_refs)
    examples = qualitative_examples(scored, scored_refs, scored_ids, k=3, seed=seed)
    div_bs = int(pcfg.get("diversity_encode_batch_size", emb_bs))
    diversity = compute_diversity(
        scored,
        topic_model.encoder,
        encode_batch_size=div_bs,
    )
    logger.info("evaluation_metrics seconds=%.2f", time.perf_counter() - t_eval0)

    summaries_path = out_dir / "summaries.json"
    with open(summaries_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    topics_payload = {
        "embedding_model": cfg["model"]["embedding_model"],
        "n_clusters": int(tcfg["n_clusters"]),
        "train_documents_used": len(train_texts),
        "fit_split": "train",
        "topics": [
            {
                "topic_id": c,
                "label_terms": topic_labels[c],
                "train_support": train_cluster_sizes.get(c, 0),
            }
            for c in range(topic_model.n_clusters)
        ],
    }
    with open(out_dir / "topics.json", "w", encoding="utf-8") as f:
        json.dump(topics_payload, f, indent=2, ensure_ascii=False)

    eval_payload = {
        "dataset": cfg["dataset"]["name"],
        "config": cfg["dataset"]["config"],
        "eval_split": "test",
        "num_documents": len(eval_articles),
        "num_scored": len(scored),
        "failed_document_ids": failed_ids,
        "summarization_model": cfg["model"]["summarization_model"],
        "rouge": rouge_scores,
        "summary_diversity": diversity,
        "qualitative_examples": examples,
    }
    with open(out_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2, ensure_ascii=False)

    logger.info("wrote %s", summaries_path)
    logger.info("wrote %s", out_dir / "topics.json")
    logger.info("wrote %s", out_dir / "evaluation.json")
    logger.info(
        "total_runtime_seconds=%.2f parallel_stages=%s",
        time.perf_counter() - t_total0,
        parallel,
    )
    print(f"Wrote {summaries_path}")
    print(f"Wrote {out_dir / 'topics.json'}")
    print(f"Wrote {out_dir / 'evaluation.json'}")


if __name__ == "__main__":
    main()
