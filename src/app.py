"""
Gradio UI for the full LLMOps RAG pipeline.

Tabs:
  1. Setup       — parse PDF and build vector store
  2. Naive RAG   — single question + batch run of all 20
  3. Evaluation  — RAGAS batch evaluation + comparison table
  4. Agentic RAG — single question with retry visualization
"""
import json
import os
import sys
from pathlib import Path

# Ensure src/ is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
import pandas as pd

import src.config as config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_env() -> str:
    issues = []
    if not config.OPENAI_API_KEY:
        issues.append("❌ OPENAI_API_KEY not set in .env")
    if not config.LANGFUSE_PUBLIC_KEY:
        issues.append("⚠️  LANGFUSE keys not set — tracing disabled, scores won't be logged")
    if not config.PDF_PATH.exists():
        issues.append(f"❌ PDF not found: {config.PDF_PATH}")
    if not config.QUESTIONS_PATH.exists():
        issues.append(f"❌ Questions not found: {config.QUESTIONS_PATH}")
    if not issues:
        return "✅ Environment OK"
    return "\n".join(issues)


def _chroma_status() -> str:
    try:
        import chromadb
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        ef = OpenAIEmbeddingFunction(api_key=config.OPENAI_API_KEY, model_name=config.EMBEDDING_MODEL)
        col = client.get_collection(config.CHROMA_COLLECTION, embedding_function=ef)
        return f"✅ ChromaDB ready — {col.count()} chunks in '{config.CHROMA_COLLECTION}'"
    except Exception as e:
        return f"❌ ChromaDB not ready: {e}"


# ---------------------------------------------------------------------------
# Tab 1 — Setup
# ---------------------------------------------------------------------------

def setup_run_ingestion():
    from src.ingestion import run_ingestion
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_ingestion()
    return buf.getvalue() + "\n" + _chroma_status()


# ---------------------------------------------------------------------------
# Tab 2 — Naive RAG (single question)
# ---------------------------------------------------------------------------

def naive_rag_single(question: str, prompt_version: int):
    if not question.strip():
        return "Please enter a question.", "", ""
    from src.naive_rag import ask
    result = ask(question, prompt_version=prompt_version)
    ctx = "\n\n---\n\n".join(result["contexts"])
    trace_url = ""
    if result.get("trace_id") and config.LANGFUSE_HOST:
        trace_url = f"{config.LANGFUSE_HOST.rstrip('/')}/trace/{result['trace_id']}"
    return result["answer"], ctx, trace_url


def naive_rag_batch(prompt_version: int):
    from src.naive_rag import run_all_questions
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        results = run_all_questions(prompt_version=prompt_version)

    rows = []
    for r in results:
        rows.append({
            "Question": r["question"][:80] + "...",
            "Answer": r["answer"][:100] + "...",
            "Trace ID": r.get("trace_id", ""),
        })
    df = pd.DataFrame(rows)
    log = buf.getvalue()
    # Store results in a temp file for evaluation tab
    _save_results(results, f"v{prompt_version}")
    return df, log + f"\n✅ Ran {len(results)} questions. Use Evaluation tab to score them."


def _results_path(tag: str) -> Path:
    p = config.BASE_DIR / "results"
    p.mkdir(exist_ok=True)
    return p / f"results_{tag}.json"


def _save_results(results: list, tag: str):
    with open(_results_path(tag), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def _load_results(tag: str) -> list | None:
    path = _results_path(tag)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Tab 3 — Evaluation
# ---------------------------------------------------------------------------

def run_evaluation_tab(tag: str):
    results = _load_results(tag)
    if results is None:
        return None, f"❌ No results found for tag '{tag}'. Run Naive RAG batch first."

    from src.evaluation import run_evaluation
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df = run_evaluation(results, tag=tag, save_path=str(config.BASE_DIR / "results" / f"eval_{tag}.csv"))

    display_df = df[["question", "faithfulness", "context_precision", "tag"]].copy()
    display_df["question"] = display_df["question"].str[:70] + "..."
    summary = (
        f"**Tag: {tag}**\n"
        f"- Avg Faithfulness: {df['faithfulness'].mean():.4f}\n"
        f"- Avg Context Precision: {df['context_precision'].mean():.4f}\n\n"
        + buf.getvalue()
    )
    return display_df, summary


def compare_versions_tab():
    tags = ["v1", "v2", "v3"]
    dfs = {}
    for tag in tags:
        path = config.BASE_DIR / "results" / f"eval_{tag}.csv"
        if path.exists():
            dfs[tag.upper()] = pd.read_csv(path)

    if not dfs:
        return None, "❌ No evaluation results found. Run evaluations first."

    from src.evaluation import compare_versions
    summary = compare_versions(dfs)
    return summary, "✅ Comparison complete"


# ---------------------------------------------------------------------------
# Tab 4 — Agentic RAG
# ---------------------------------------------------------------------------

def agentic_rag_single(question: str):
    if not question.strip():
        return "Please enter a question.", "", "", ""
    from src.agentic_rag import ask_agentic
    result = ask_agentic(question)
    ctx = "\n\n---\n\n".join(result["contexts"])
    metadata = (
        f"Attempts: {result['attempts']}\n"
        f"Final decision: {result['decision']}\n"
        f"Reflection: {result['reflection']}\n"
        f"Reformulated query: {result.get('reformulated_question', 'N/A')}"
    )
    trace_url = ""
    if result.get("trace_id") and config.LANGFUSE_HOST:
        trace_url = f"{config.LANGFUSE_HOST.rstrip('/')}/trace/{result['trace_id']}"
    return result["answer"], ctx, metadata, trace_url


def agentic_rag_batch():
    from src.agentic_rag import run_all_questions_agentic
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        results = run_all_questions_agentic()

    rows = [
        {
            "Question": r["question"][:70] + "...",
            "Attempts": r["attempts"],
            "Decision": r["decision"],
            "Answer": r["answer"][:80] + "...",
        }
        for r in results
    ]
    df = pd.DataFrame(rows)
    _save_results(results, "v3")
    return df, buf.getvalue() + "\n✅ Done. Use Evaluation tab (tag=v3) to score."


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    with gr.Blocks(title="LLMOps RAG Pipeline", theme=gr.themes.Soft()) as app:
        gr.Markdown("# LLMOps RAG Pipeline — АО «Баян Сулу»")
        gr.Markdown(f"**Model:** {config.LLM_MODEL} | **Embeddings:** {config.EMBEDDING_MODEL} | **VectorDB:** ChromaDB")

        with gr.Tab("1. Setup"):
            gr.Markdown("### Environment & Ingestion")
            env_status = gr.Textbox(label="Environment status", value=_check_env(), interactive=False, lines=4)
            chroma_status = gr.Textbox(label="Vector store status", value=_chroma_status(), interactive=False)
            ingest_btn = gr.Button("▶ Parse PDF + Build Vector Store", variant="primary")
            ingest_log = gr.Textbox(label="Log", lines=15, interactive=False)
            ingest_btn.click(fn=setup_run_ingestion, outputs=ingest_log)

        with gr.Tab("2. Naive RAG"):
            gr.Markdown("### Single Question")
            with gr.Row():
                q_input = gr.Textbox(label="Question", placeholder="Введите вопрос...", lines=2, scale=4)
                pv_select = gr.Dropdown(choices=[1, 2], value=1, label="Prompt version", scale=1)
            ask_btn = gr.Button("Ask", variant="primary")
            answer_out = gr.Textbox(label="Answer", lines=4)
            ctx_out = gr.Textbox(label="Retrieved context", lines=8)
            trace_link = gr.Textbox(label="LangFuse trace URL")
            ask_btn.click(fn=naive_rag_single, inputs=[q_input, pv_select], outputs=[answer_out, ctx_out, trace_link])

            gr.Markdown("### Batch Run (all 20 questions)")
            pv_batch = gr.Dropdown(choices=[1, 2], value=1, label="Prompt version")
            batch_btn = gr.Button("▶ Run All 20 Questions", variant="primary")
            batch_table = gr.DataFrame(label="Results")
            batch_log = gr.Textbox(label="Log", lines=6)
            batch_btn.click(fn=naive_rag_batch, inputs=[pv_batch], outputs=[batch_table, batch_log])

        with gr.Tab("3. Evaluation (RAGAS)"):
            gr.Markdown("### Run RAGAS Evaluation")
            eval_tag = gr.Dropdown(choices=["v1", "v2", "v3"], value="v1", label="Tag (must match batch run above)")
            eval_btn = gr.Button("▶ Evaluate", variant="primary")
            eval_table = gr.DataFrame(label="Per-question scores")
            eval_summary = gr.Markdown()
            eval_btn.click(fn=run_evaluation_tab, inputs=[eval_tag], outputs=[eval_table, eval_summary])

            gr.Markdown("### Compare V1 vs V2 vs V3")
            compare_btn = gr.Button("▶ Compare All Versions")
            compare_table = gr.DataFrame(label="Comparison")
            compare_log = gr.Textbox(label="Status")
            compare_btn.click(fn=compare_versions_tab, outputs=[compare_table, compare_log])

        with gr.Tab("4. Agentic RAG (LangGraph)"):
            gr.Markdown("### Single Question")
            aq_input = gr.Textbox(label="Question", placeholder="Введите вопрос...", lines=2)
            a_ask_btn = gr.Button("Ask (Agentic)", variant="primary")
            a_answer = gr.Textbox(label="Answer", lines=4)
            a_ctx = gr.Textbox(label="Retrieved context", lines=8)
            a_meta = gr.Textbox(label="Reflector metadata (attempts / decision / reflection)", lines=5)
            a_trace = gr.Textbox(label="LangFuse trace URL")
            a_ask_btn.click(fn=agentic_rag_single, inputs=[aq_input], outputs=[a_answer, a_ctx, a_meta, a_trace])

            gr.Markdown("### Batch Run (all 20 questions)")
            a_batch_btn = gr.Button("▶ Run All 20 Questions (Agentic)", variant="primary")
            a_batch_table = gr.DataFrame(label="Results")
            a_batch_log = gr.Textbox(label="Log", lines=8)
            a_batch_btn.click(fn=agentic_rag_batch, outputs=[a_batch_table, a_batch_log])

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
