import streamlit as st
import pandas as pd
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from data_loader import load_csv_in_chunks, detect_text_column
from pipeline_worker import apply_llm_batch, apply_nlp_batch, init_nlp_worker, process_rows_batch
from utils import CORE_FIELDS, count_missing_core_fields, export_record, export_results_json, needs_nlp

DEFAULT_WORKERS = 8
CHUNK_SIZE = 2000
RESULT_BATCH_SIZE = 500

STAGE_LABELS = {
    None: "Upload a file to begin",
    "regex_done": "Step 1 complete — review regex results",
    "nlp_done": "Step 2 complete — review NLP enrichment",
    "llm_done": "Step 3 complete — LLM validation applied",
}


def init_pipeline_state():
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = {
            "stage": None,
            "results": [],
            "metrics": {},
            "file_id": None,
        }


def reset_pipeline_for_file(file_id: str):
    st.session_state.pipeline = {
        "stage": None,
        "results": [],
        "metrics": {},
        "file_id": file_id,
    }


def display_metrics(metrics: dict, container, label: str = "Processing Metrics"):
    with container.container():
        st.subheader(label)
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows Scanned", metrics.get("total_rows", 0))
        col2.metric("Real Estate Found", metrics.get("real_estate_found", 0))
        col3.metric("Extracted Listings", metrics.get("extracted", len(metrics.get("results", []))))

        col4, col5, col6 = st.columns(3)
        col4.metric("Processing Time (s)", f"{metrics.get('processing_time', 0):.2f}")
        col5.metric("Missing Core Fields", metrics.get("missing_core_fields", 0))
        rows_per_sec = metrics.get("rows_per_sec", 0)
        col6.metric("Throughput (rows/s)", f"{rows_per_sec:.1f}" if rows_per_sec else "—")


def summarize_results(results: list) -> dict:
    missing_core = sum(count_missing_core_fields(row) for row in results)
    needs_nlp_count = sum(1 for row in results if needs_nlp(row))
    avg_confidence = (
        sum(row.get("_confidence", 0) for row in results) / len(results) if results else 0
    )
    return {
        "missing_core_fields": missing_core,
        "needs_nlp_count": needs_nlp_count,
        "avg_confidence": avg_confidence,
    }


def merge_batch_metrics(metrics: dict, batch_stats: dict, batch_results: list, start_time: float):
    metrics["total_rows"] += batch_stats.get("total_rows", 0)
    metrics["real_estate_found"] += batch_stats.get("real_estate_found", 0)
    metrics["extracted"] += batch_stats.get("extracted", 0)
    metrics["results"].extend(batch_results)
    elapsed = time.time() - start_time
    metrics["processing_time"] = elapsed
    if elapsed > 0 and metrics["total_rows"]:
        metrics["rows_per_sec"] = metrics["total_rows"] / elapsed


def process_file_parallel(
    uploaded_file,
    text_col: str,
    num_workers: int,
    metrics_container,
    progress_bar,
    stages=("regex",),
    initializer=None,
):
    metrics = {
        "total_rows": 0,
        "real_estate_found": 0,
        "extracted": 0,
        "processing_time": 0.0,
        "rows_per_sec": 0.0,
        "results": [],
    }
    start_time = time.time()
    chunk_iter = load_csv_in_chunks(uploaded_file, chunk_size=CHUNK_SIZE)
    max_pending = max(num_workers * 2, 4)

    def submit_chunk(executor, chunk):
        records = [(idx, row.to_dict()) for idx, row in chunk.iterrows()]
        return executor.submit(process_rows_batch, (records, text_col, stages))

    with ProcessPoolExecutor(max_workers=num_workers, initializer=initializer) as executor:
        pending = {}

        for _ in range(max_pending):
            try:
                chunk = next(chunk_iter)
            except StopIteration:
                break
            pending[submit_chunk(executor, chunk)] = True

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                del pending[future]
                batch_stats, batch_results = future.result()
                merge_batch_metrics(metrics, batch_stats, batch_results, start_time)

                if metrics["total_rows"] % 1000 < CHUNK_SIZE:
                    display_metrics(metrics, metrics_container)

                try:
                    chunk = next(chunk_iter)
                except StopIteration:
                    continue
                pending[submit_chunk(executor, chunk)] = True

    metrics["processing_time"] = time.time() - start_time
    if metrics["processing_time"] > 0:
        metrics["rows_per_sec"] = metrics["total_rows"] / metrics["processing_time"]

    summary = summarize_results(metrics["results"])
    metrics.update(summary)
    display_metrics(metrics, metrics_container)
    progress_bar.progress(100)
    return metrics


def enrich_results_parallel(
    results: list,
    batch_fn,
    num_workers: int,
    metrics_container,
    progress_bar,
    stage_label: str,
    initializer=init_nlp_worker,
):
    if not results:
        return results, {"processing_time": 0.0, "results": []}

    start_time = time.time()
    batches = [
        results[i : i + RESULT_BATCH_SIZE] for i in range(0, len(results), RESULT_BATCH_SIZE)
    ]
    updated_results = []
    aggregate_stats = {"processed": 0, "improved": 0, "skipped": 0, "updated": 0}
    completed = 0

    with ProcessPoolExecutor(max_workers=num_workers, initializer=initializer) as executor:
        pending = {executor.submit(batch_fn, batch): batch for batch in batches[: num_workers * 2]}
        batch_iter = iter(batches[num_workers * 2 :])

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                del pending[future]
                batch_stats, batch_results = future.result()
                for key in aggregate_stats:
                    aggregate_stats[key] += batch_stats.get(key, 0)
                updated_results.extend(batch_results)
                completed += 1
                progress_bar.progress(min(int(completed / len(batches) * 100), 99))

                try:
                    next_batch = next(batch_iter)
                    pending[executor.submit(batch_fn, next_batch)] = next_batch
                except StopIteration:
                    pass

    elapsed = time.time() - start_time
    summary = summarize_results(updated_results)
    metrics = {
        "processing_time": elapsed,
        "results": updated_results,
        **aggregate_stats,
        **summary,
    }
    display_metrics(
        {
            "total_rows": len(updated_results),
            "real_estate_found": len(updated_results),
            "extracted": len(updated_results),
            "processing_time": elapsed,
            "missing_core_fields": summary["missing_core_fields"],
        },
        metrics_container,
        label=f"{stage_label} Metrics",
    )
    progress_bar.progress(100)
    return updated_results, metrics


def render_stage_indicator(stage):
    steps = [
        ("1. Regex", stage in ("regex_done", "nlp_done", "llm_done")),
        ("2. NLP", stage in ("nlp_done", "llm_done")),
        ("3. LLM", stage == "llm_done"),
    ]
    cols = st.columns(3)
    for col, (label, done) in zip(cols, steps):
        col.markdown(f"{'✅' if done else '⬜'} **{label}**")


def render_results_preview(results: list):
    if not results:
        st.warning("No real-estate listings found.")
        return

    summary = summarize_results(results)
    st.caption(
        f"{len(results):,} listings · "
        f"{summary['needs_nlp_count']:,} still missing price/area/rooms · "
        f"avg confidence {summary['avg_confidence']:.0%}"
    )

    preview_rows = [export_record(row, index) for index, row in enumerate(results[:20])]
    preview_df = pd.DataFrame(preview_rows)
    preview_cols = [
        "id",
        "price",
        "area_total_sqm",
        "number_of_rooms",
        "currency",
        "listing_type",
        "floor",
        "floor_count",
        "channel",
        "region",
        "original_text",
    ]
    preview_cols = [col for col in preview_cols if col in preview_df.columns]
    st.dataframe(preview_df[preview_cols].head(20), use_container_width=True)


def render_download_button(results: list, file_stem: str):
    if not results:
        return

    st.subheader("Download")
    json_data = export_results_json(results).encode("utf-8")
    export_rows = [export_record(row, index) for index, row in enumerate(results)]
    csv_data = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")

    col1, col2 = st.columns(2)
    col1.download_button(
        label="Download JSON",
        data=json_data,
        file_name=f"{file_stem}.json",
        mime="application/json",
    )
    col2.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=f"{file_stem}.csv",
        mime="text/csv",
    )

    with st.expander("Preview JSON (first record)"):
        st.code(export_results_json(results[:1], indent=2), language="json")


def main():
    st.title("Real Estate Extraction Pipeline")
    st.write(
        "Run in stages: **Regex first** (fast) → review → optionally **NLP** → optionally **LLM**."
    )

    init_pipeline_state()

    num_workers = st.sidebar.slider(
        "Parallel workers",
        min_value=1,
        max_value=16,
        value=DEFAULT_WORKERS,
        help="More workers help NLP/LLM stages. Regex is very fast even with fewer workers.",
    )

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is None:
        st.info("Upload a CSV to start with Step 1 (regex extraction).")
        return

    file_id = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.pipeline.get("file_id") != file_id:
        reset_pipeline_for_file(file_id)

    columns, sample_df = detect_text_column(uploaded_file)
    text_col = "text" if "text" in columns else columns[-1]

    st.subheader("CSV Preview (first 5 rows)")
    st.dataframe(sample_df)

    pipeline = st.session_state.pipeline
    render_stage_indicator(pipeline["stage"])
    st.caption(STAGE_LABELS.get(pipeline["stage"], STAGE_LABELS[None]))

    # --- Step 1: Regex ---
    st.header("Step 1 — Regex extraction")
    st.write("Fast pass: filter real-estate ads and extract structured fields with regex only.")

    if pipeline["stage"] is None:
        if st.button("Run regex extraction", type="primary"):
            metrics_container = st.empty()
            progress_bar = st.progress(0)
            try:
                with st.spinner("Running regex extraction..."):
                    metrics = process_file_parallel(
                        uploaded_file,
                        text_col,
                        num_workers,
                        metrics_container,
                        progress_bar,
                        stages=("regex",),
                    )
                pipeline["results"] = metrics.pop("results")
                pipeline["metrics"] = metrics
                pipeline["stage"] = "regex_done"
                st.session_state.pipeline = pipeline
                st.rerun()
            except Exception as e:
                st.error(f"Error during regex extraction: {e}")
    else:
        if pipeline["stage"] == "regex_done":
            render_results_preview(pipeline["results"])
            render_download_button(pipeline["results"], "extracted_regex.csv")

            summary = summarize_results(pipeline["results"])
            if summary["needs_nlp_count"]:
                st.info(
                    f"**{summary['needs_nlp_count']:,}** listings are missing one or more of "
                    f"{', '.join(CORE_FIELDS)}. You can send only those to NLP next."
                )
            else:
                st.success("Regex filled all core fields — NLP is optional.")

            st.header("Step 2 — NLP enrichment (optional)")
            st.write(
                "GLiNER fills gaps regex missed. This is slower — run it only if you want better coverage."
            )
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Continue to NLP →", type="primary"):
                    metrics_container = st.empty()
                    progress_bar = st.progress(0)
                    try:
                        with st.spinner("Running NLP on listings with missing fields..."):
                            updated, metrics = enrich_results_parallel(
                                pipeline["results"],
                                apply_nlp_batch,
                                num_workers,
                                metrics_container,
                                progress_bar,
                                "NLP",
                            )
                        pipeline["results"] = updated
                        pipeline["metrics"]["nlp"] = metrics
                        pipeline["stage"] = "nlp_done"
                        st.session_state.pipeline = pipeline
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error during NLP enrichment: {e}")
            with col2:
                if st.button("Skip NLP & Go to LLM →"):
                    pipeline["stage"] = "nlp_done"
                    st.session_state.pipeline = pipeline
                    st.rerun()

    if pipeline["stage"] in ("nlp_done", "llm_done"):
        if pipeline["stage"] == "nlp_done":
            if "nlp" in pipeline["metrics"]:
                st.header("Step 2 — NLP results")
                nlp_stats = pipeline["metrics"]["nlp"]
                st.success(
                    f"NLP processed **{nlp_stats.get('processed', 0):,}** rows, "
                    f"improved **{nlp_stats.get('improved', 0):,}**, "
                    f"skipped **{nlp_stats.get('skipped', 0):,}** (already complete)."
                )
                render_results_preview(pipeline["results"])
                render_download_button(pipeline["results"], "extracted_regex_nlp.csv")
            else:
                st.info("NLP enrichment was skipped.")

            st.header("Step 3 — LLM validation (optional)")
            st.write(
                "Send results to a local LLM (e.g. Ollama/LM Studio) for validation and cleanup. "
                "Make sure your local LLM API is running!"
            )
            if st.button("Continue to LLM →", type="primary"):
                metrics_container = st.empty()
                progress_bar = st.progress(0)
                try:
                    with st.spinner("Running LLM validation (stub)..."):
                        updated, metrics = enrich_results_parallel(
                            pipeline["results"],
                            apply_llm_batch,
                            num_workers=1,
                            metrics_container=metrics_container,
                            progress_bar=progress_bar,
                            stage_label="LLM",
                            initializer=None,
                        )
                    pipeline["results"] = updated
                    pipeline["metrics"]["llm"] = metrics
                    pipeline["stage"] = "llm_done"
                    st.session_state.pipeline = pipeline
                    st.rerun()
                except Exception as e:
                    st.error(f"Error during LLM validation: {e}")

        if pipeline["stage"] == "llm_done":
            st.header("Step 3 — LLM results")
            render_results_preview(pipeline["results"])
            render_download_button(pipeline["results"], "extracted_regex_nlp_llm.csv")
            st.success("Pipeline complete.")

    if pipeline["stage"] is not None:
        if st.sidebar.button("Reset pipeline"):
            reset_pipeline_for_file(file_id)
            st.rerun()


if __name__ == "__main__":
    main()
