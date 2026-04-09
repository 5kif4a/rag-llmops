"""
Agentic RAG with LangGraph.

Graph:
  START → retrieve → generate → reflect
  reflect:
    "accept"           → END
    "retry_retrieval"  → reformulate → retrieve
    "retry_generation" → generate
    attempt >= 3       → END (forced)
"""
import json
from typing import TypedDict, List, Literal, Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START

import src.config as config
from src.ingestion import get_langchain_retriever


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgenticRAGState(TypedDict):
    question: str
    reformulated_question: str
    context: List[str]
    answer: str
    reflection: str
    decision: Literal["accept", "retry_retrieval", "retry_generation", ""]
    attempt: int


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------

def retrieve_node(state: AgenticRAGState) -> AgenticRAGState:
    query = state.get("reformulated_question") or state["question"]
    retriever = get_langchain_retriever(top_k=config.TOP_K)
    docs = retriever.invoke(query)
    return {**state, "context": [doc.page_content for doc in docs]}


def generate_node(state: AgenticRAGState) -> AgenticRAGState:
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=0,
        openai_api_key=config.OPENAI_API_KEY,
    )
    context_text = "\n\n---\n\n".join(state["context"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", config.DEFAULT_PROMPT_V2),
    ])
    # DEFAULT_PROMPT_V2 uses {context} and {question}
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": state["question"]})
    return {**state, "answer": answer, "attempt": state.get("attempt", 0) + 1}


_REFLECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a strict QA judge. Evaluate the RAG answer and return a JSON object.

Criteria:
1. Context relevance: Are the retrieved chunks relevant to the question?
2. Faithfulness: Is the answer grounded in the context (no hallucinations)?
3. Completeness: Does the answer fully address the question?

Return ONLY valid JSON, no markdown:
{{
  "decision": "accept" | "retry_retrieval" | "retry_generation",
  "reflection": "brief explanation of your decision"
}}

Rules:
- "accept": answer is correct, faithful, and complete
- "retry_retrieval": context is irrelevant or missing key info → need to re-search
- "retry_generation": context is OK but answer is wrong/incomplete → regenerate"""),
    ("human", """Question: {question}

Retrieved context:
{context}

Generated answer:
{answer}

Evaluate and return JSON:"""),
])


def reflect_node(state: AgenticRAGState) -> AgenticRAGState:
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=0,
        openai_api_key=config.OPENAI_API_KEY,
    )
    context_text = "\n\n---\n\n".join(state["context"])
    chain = _REFLECT_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "question": state["question"],
        "context": context_text,
        "answer": state["answer"],
    })

    try:
        parsed = json.loads(raw.strip())
        decision = parsed.get("decision", "accept")
        reflection = parsed.get("reflection", raw)
    except json.JSONDecodeError:
        decision = "accept"
        reflection = raw

    # Normalize decision
    if decision not in ("accept", "retry_retrieval", "retry_generation"):
        decision = "accept"

    return {**state, "decision": decision, "reflection": reflection}


_REFORMULATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You reformulate search queries to improve document retrieval. "
               "Output ONLY the new search query, nothing else."),
    ("human", """Original question: {question}
Retrieval feedback: {reflection}

Write an improved search query that will find more relevant information:"""),
])


def reformulate_node(state: AgenticRAGState) -> AgenticRAGState:
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=0.3,
        openai_api_key=config.OPENAI_API_KEY,
    )
    chain = _REFORMULATE_PROMPT | llm | StrOutputParser()
    new_query = chain.invoke({
        "question": state["question"],
        "reflection": state.get("reflection", ""),
    })
    return {**state, "reformulated_question": new_query.strip()}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def route_after_reflect(state: AgenticRAGState) -> str:
    if state.get("attempt", 0) >= 3:
        return END
    decision = state.get("decision", "accept")
    if decision == "retry_retrieval":
        return "reformulate"
    if decision == "retry_generation":
        return "generate"
    return END


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

def build_graph():
    builder = StateGraph(AgenticRAGState)

    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("reflect", reflect_node)
    builder.add_node("reformulate", reformulate_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "reflect")
    builder.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {
            "reformulate": "reformulate",
            "generate": "generate",
            END: END,
        },
    )
    builder.add_edge("reformulate", "retrieve")

    return builder.compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def ask_agentic(
    question: str,
    session_id: str | None = None,
) -> dict[str, Any]:
    """
    Run a question through Agentic RAG with LangFuse tracing.
    Returns final state dict.
    """
    graph = get_graph()

    callbacks = []
    if config.LANGFUSE_PUBLIC_KEY:
        from langfuse.callback import CallbackHandler
        handler = CallbackHandler(
            public_key=config.LANGFUSE_PUBLIC_KEY,
            secret_key=config.LANGFUSE_SECRET_KEY,
            host=config.LANGFUSE_HOST,
            trace_name="agentic-rag",
            session_id=session_id,
        )
        callbacks = [handler]

    initial_state: AgenticRAGState = {
        "question": question,
        "reformulated_question": "",
        "context": [],
        "answer": "",
        "reflection": "",
        "decision": "",
        "attempt": 0,
    }

    invoke_config: dict = {}
    if callbacks:
        invoke_config["callbacks"] = callbacks

    final_state = graph.invoke(initial_state, config=invoke_config)

    trace_id = None
    if callbacks and hasattr(callbacks[0], "get_trace_id"):
        trace_id = callbacks[0].get_trace_id()

    return {
        "question": question,
        "answer": final_state.get("answer", ""),
        "contexts": final_state.get("context", []),
        "reflection": final_state.get("reflection", ""),
        "decision": final_state.get("decision", ""),
        "attempts": final_state.get("attempt", 0),
        "reformulated_question": final_state.get("reformulated_question", ""),
        "trace_id": trace_id,
    }


def run_all_questions_agentic(session_id: str | None = None) -> list[dict]:
    """Run all 20 questions through Agentic RAG."""
    with open(config.QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)

    results = []
    for i, item in enumerate(questions, 1):
        q = item["question"]
        gt = item["ground_truth"]
        print(f"  [{i}/{len(questions)}] {q[:60]}...")
        result = ask_agentic(q, session_id=session_id)
        result["ground_truth"] = gt
        results.append(result)
        print(f"    attempts={result['attempts']}, decision={result['decision']}")

    return results
