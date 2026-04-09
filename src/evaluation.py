"""
RAGAS evaluation: Faithfulness + Context Precision.
Logs scores back to LangFuse traces.
"""
import json
import os
from typing import Any

import pandas as pd

import src.config as config


# ---------------------------------------------------------------------------
# RAGAS evaluation
# ---------------------------------------------------------------------------

def evaluate_with_ragas(results: list[dict]) -> pd.DataFrame:
    """
    Run RAGAS on a list of {question, answer, contexts, ground_truth} dicts.
    Returns DataFrame with per-question metrics.
    """
    from ragas import evaluate, EvaluationDataset
    from ragas.metrics import Faithfulness, ContextPrecision
    from ragas.dataset_schema import SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    ragas_llm = LangchainLLMWrapper(
        ChatOpenAI(model=config.LLM_MODEL, temperature=0, openai_api_key=config.OPENAI_API_KEY)
    )
    ragas_emb = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=config.EMBEDDING_MODEL, openai_api_key=config.OPENAI_API_KEY)
    )

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r.get("ground_truth", ""),
        )
        for r in results
    ]
    dataset = EvaluationDataset(samples=samples)

    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(llm=ragas_llm),
            ContextPrecision(llm=ragas_llm),
        ],
    )
    df = result.to_pandas()

    # Rename columns to match our naming convention
    df = df.rename(columns={
        "user_input": "question",
        "response": "answer",
        "faithfulness": "faithfulness",
        "context_precision": "context_precision",
    })
    return df


# ---------------------------------------------------------------------------
# Log scores to LangFuse
# ---------------------------------------------------------------------------

def log_scores_to_langfuse(results: list[dict], df: pd.DataFrame) -> None:
    """
    Attach RAGAS scores to LangFuse traces.
    `results` must contain `trace_id` from naive_rag.ask().
    `df` must have `faithfulness` and `context_precision` columns.
    """
    if not config.LANGFUSE_PUBLIC_KEY:
        print("  [LangFuse] Keys not set — skipping score logging")
        return

    from langfuse import Langfuse
    lf = Langfuse(
        public_key=config.LANGFUSE_PUBLIC_KEY,
        secret_key=config.LANGFUSE_SECRET_KEY,
        host=config.LANGFUSE_HOST,
    )

    for i, (result, (_, row)) in enumerate(zip(results, df.iterrows())):
        trace_id = result.get("trace_id")
        if not trace_id:
            print(f"  [LangFuse] No trace_id for question {i+1}, skipping")
            continue

        for metric in ("faithfulness", "context_precision"):
            value = row.get(metric)
            if value is not None and not pd.isna(value):
                lf.score(
                    trace_id=trace_id,
                    name=metric,
                    value=float(value),
                    comment=f"RAGAS {metric}",
                )

    lf.flush()
    print(f"  [LangFuse] Logged scores for {len(results)} traces")


# ---------------------------------------------------------------------------
# Full evaluation run
# ---------------------------------------------------------------------------

def run_evaluation(
    results: list[dict],
    tag: str = "v1",
    save_path: str | None = None,
) -> pd.DataFrame:
    """
    Evaluate RAG results with RAGAS and log to LangFuse.

    Args:
        results: output from naive_rag.run_all_questions()
        tag: label for this run (v1, v2, v3-embedding-v2)
        save_path: optional CSV path to save results
    """
    print(f"Running RAGAS evaluation (tag={tag})...")
    df = evaluate_with_ragas(results)

    avg_faith = df["faithfulness"].mean()
    avg_prec = df["context_precision"].mean()
    print(f"  Avg Faithfulness:      {avg_faith:.4f}")
    print(f"  Avg Context Precision: {avg_prec:.4f}")

    # Add metadata
    df["tag"] = tag
    df["trace_id"] = [r.get("trace_id", "") for r in results]
    df["ground_truth"] = [r.get("ground_truth", "") for r in results]

    if save_path:
        df.to_csv(save_path, index=False)
        print(f"  Saved to {save_path}")

    print("Logging scores to LangFuse...")
    log_scores_to_langfuse(results, df)

    return df


def compare_versions(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Summarize multiple evaluation runs.

    Args:
        dfs: {"V1": df_v1, "V2": df_v2, "V3": df_v3}

    Returns:
        Summary DataFrame with avg metrics per version.
    """
    rows = []
    for label, df in dfs.items():
        rows.append({
            "Config": label,
            "Avg Faithfulness": df["faithfulness"].mean(),
            "Avg Context Precision": df["context_precision"].mean(),
        })
    return pd.DataFrame(rows)
