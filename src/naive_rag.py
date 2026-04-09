"""
Naive RAG pipeline with LangFuse tracing and dynamic prompt management.

Supports two prompt versions:
- V1: fetched from LangFuse "rag-prompt" (or fallback default)
- V2: fetched from LangFuse "rag-prompt" latest version (after you update it in UI)
"""
import json
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

import src.config as config
from src.ingestion import get_langchain_retriever


# ---------------------------------------------------------------------------
# LangFuse helpers
# ---------------------------------------------------------------------------

def get_langfuse_client():
    from langfuse import Langfuse
    return Langfuse(
        public_key=config.LANGFUSE_PUBLIC_KEY,
        secret_key=config.LANGFUSE_SECRET_KEY,
        host=config.LANGFUSE_HOST,
    )


def get_langfuse_handler(trace_name: str, session_id: str | None = None):
    from langfuse.callback import CallbackHandler
    return CallbackHandler(
        public_key=config.LANGFUSE_PUBLIC_KEY,
        secret_key=config.LANGFUSE_SECRET_KEY,
        host=config.LANGFUSE_HOST,
        trace_name=trace_name,
        session_id=session_id,
    )


def get_prompt_template(version: int | None = None) -> str:
    """
    Fetch prompt from LangFuse UI.
    Falls back to DEFAULT_PROMPT_V1 / V2 if LangFuse not configured.

    To set up:
    1. Go to cloud.langfuse.com → Prompts → Create
    2. Name: "rag-prompt", Type: Text
    3. Content: paste config.DEFAULT_PROMPT_V1 as V1
    4. Later create V2 with improved content
    """
    if not config.LANGFUSE_PUBLIC_KEY:
        fallback = config.DEFAULT_PROMPT_V2 if version == 2 else config.DEFAULT_PROMPT_V1
        print("  [LangFuse] Keys not set — using hardcoded fallback prompt")
        return fallback

    try:
        lf = get_langfuse_client()
        if version is not None:
            prompt_obj = lf.get_prompt("rag-prompt", version=version)
        else:
            prompt_obj = lf.get_prompt("rag-prompt")
        template = prompt_obj.prompt
        print(f"  [LangFuse] Fetched prompt 'rag-prompt' (version={getattr(prompt_obj, 'version', 'latest')})")
        return template
    except Exception as e:
        print(f"  [LangFuse] Could not fetch prompt: {e} — using fallback")
        fallback = config.DEFAULT_PROMPT_V2 if version == 2 else config.DEFAULT_PROMPT_V1
        return fallback


# ---------------------------------------------------------------------------
# RAG chain
# ---------------------------------------------------------------------------

def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(prompt_template: str, top_k: int = config.TOP_K):
    """Build a LangChain LCEL RAG chain."""
    retriever = get_langchain_retriever(top_k=top_k)
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=0,
        openai_api_key=config.OPENAI_API_KEY,
    )
    prompt = PromptTemplate.from_template(prompt_template)
    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def ask(
    question: str,
    prompt_version: int | None = None,
    session_id: str | None = None,
    top_k: int = config.TOP_K,
) -> dict[str, Any]:
    """
    Run a single question through Naive RAG with LangFuse tracing.

    Returns:
        {question, answer, contexts, trace_id}
    """
    template = get_prompt_template(version=prompt_version)
    chain, retriever = build_rag_chain(template, top_k=top_k)

    handler = get_langfuse_handler(
        trace_name=f"naive-rag-v{prompt_version or 1}",
        session_id=session_id,
    )

    # Retrieve contexts separately for RAGAS (retriever doesn't stream IDs through chain)
    raw_docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in raw_docs]

    answer = chain.invoke(question, config={"callbacks": [handler]})
    trace_id = handler.get_trace_id()

    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "trace_id": trace_id,
    }


def run_all_questions(
    prompt_version: int | None = None,
    session_id: str | None = None,
) -> list[dict]:
    """Run all 20 questions from ragas_questions.json."""
    with open(config.QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)

    results = []
    for i, item in enumerate(questions, 1):
        q = item["question"]
        gt = item["ground_truth"]
        print(f"  [{i}/{len(questions)}] {q[:60]}...")
        result = ask(q, prompt_version=prompt_version, session_id=session_id)
        result["ground_truth"] = gt
        results.append(result)

    return results
