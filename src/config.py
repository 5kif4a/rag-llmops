import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / "cache"
CHROMA_DIR = BASE_DIR / "chroma_db"
PDF_PATH = BASE_DIR / "doc.pdf"
QUESTIONS_PATH = BASE_DIR / "ragas_questions.json"

CACHE_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

CHROMA_COLLECTION = "bayan_sulu"

# Best hyperparams from project 4 experiments
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200
TOP_K = 5

# Default prompt V1 — upload this to LangFuse UI under name "rag-prompt"
DEFAULT_PROMPT_V1 = """You are an assistant for АО «Баян Сулу» annual report Q&A.
Answer the question using ONLY the provided context. If the answer is not in the context, say "Информация не найдена в документе."

Context:
{context}

Question: {question}

Answer:"""

# Prompt V2 — with few-shot examples and stricter instructions
# Upload to LangFuse UI as a new version of "rag-prompt"
DEFAULT_PROMPT_V2 = """You are a precise assistant for АО «Баян Сулу» annual report Q&A.
Use ONLY the information from the provided context. Do not hallucinate or add information not present in the context.
Be concise and accurate. Include specific numbers and dates when available.

## Few-shot examples:

Context: "Кустанайская кондитерская фабрика была введена в эксплуатацию в декабре 1974 года. Проектная мощность составляла 24 560 тонн кондитерских изделий в год."
Question: В каком году была введена в эксплуатацию фабрика?
Answer: Кустанайская кондитерская фабрика была введена в эксплуатацию в декабре 1974 года.

Context: "АО «Баян Сулу» занимает 6,1% рынка кондитерских изделий в РК."
Question: Какую долю рынка занимает Баян Сулу?
Answer: АО «Баян Сулу» занимает 6,1% рынка кондитерских изделий в Казахстане.

## Now answer:

Context:
{context}

Question: {question}

Answer (based strictly on context above):"""
