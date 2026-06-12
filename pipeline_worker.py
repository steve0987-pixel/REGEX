"""Multiprocessing workers for the extraction pipeline."""

from classifier import is_real_estate
from extractor import apply_llm_to_result, apply_nlp_to_result, process_row_dict
from utils import format_output, needs_nlp

_nlp_model_loaded = False


def init_nlp_worker():
    """Load the NLP model once per worker process."""
    global _nlp_model_loaded
    if not _nlp_model_loaded:
        from extractor import preload_nlp_model

        preload_nlp_model()
        _nlp_model_loaded = True


def process_rows_batch(batch_args: tuple) -> tuple:
    """
    Stage 1: scan CSV rows and extract with regex (and optional stages).

    batch_args: (records, text_column, stages)
    Returns: (stats_dict, results_list)
    """
    records, text_column, stages = batch_args
    stats = {"total_rows": 0, "real_estate_found": 0, "extracted": 0}
    results = []

    for row_index, row_dict in records:
        stats["total_rows"] += 1
        text_content = str(row_dict.get(text_column, ""))
        if not is_real_estate(text_content):
            continue

        stats["real_estate_found"] += 1
        extracted, method = process_row_dict(row_dict, text_column=text_column, stages=stages)
        stats["extracted"] += 1
        results.append(
            format_output(extracted, row_dict, ad_index=0, method=method)
        )

    return stats, results


def apply_nlp_batch(result_batch: list) -> tuple:
    """Stage 2: run NLP only on rows that still have missing core fields."""
    stats = {"processed": 0, "improved": 0, "skipped": 0}
    updated = []

    for result in result_batch:
        if not needs_nlp(result):
            stats["skipped"] += 1
            updated.append(result)
            continue

        before = sum(1 for field in ("price", "area_total_sqm", "number_of_rooms") if result.get(field) is None)
        stats["processed"] += 1
        enriched = apply_nlp_to_result(result)
        after = sum(1 for field in ("price", "area_total_sqm", "number_of_rooms") if enriched.get(field) is None)
        if after < before:
            stats["improved"] += 1
        updated.append(enriched)

    return stats, updated


def apply_llm_batch(result_batch: list) -> tuple:
    """Stage 3: run LLM validation/enrichment on each result row."""
    stats = {"processed": 0, "updated": 0}
    updated = []

    for result in result_batch:
        stats["processed"] += 1
        enriched = apply_llm_to_result(result)
        if enriched != result:
            stats["updated"] += 1
        updated.append(enriched)

    return stats, updated
