"""
PDF ingestion: DocLing (layout-aware) → ChromaDB
Run once to build the vector store. Results are cached.
"""
import json
import re
import sys
from pathlib import Path
from typing import List, Dict

import tiktoken

import src.config as config


# ---------------------------------------------------------------------------
# PDF parsing with DocLing
# ---------------------------------------------------------------------------

def parse_pdf(pdf_path: Path | str = config.PDF_PATH) -> str:
    """Parse PDF with DocLing; return markdown text. Caches result to disk."""
    cache_file = config.CACHE_DIR / (Path(pdf_path).stem + "_parsed.json")
    if cache_file.exists():
        print(f"  Cache hit: {cache_file.name}")
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)["markdown"]

    print(f"  Parsing {Path(pdf_path).name} with DocLing (may take a few minutes)...")
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    markdown = result.document.export_to_markdown()

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump({"markdown": markdown}, f, ensure_ascii=False)

    print(f"  Saved parsed markdown to {cache_file.name}")
    return markdown


# ---------------------------------------------------------------------------
# Layout-aware chunking (adapted from project 4)
# ---------------------------------------------------------------------------

def _count_tokens(text: str, enc: tiktoken.Encoding) -> int:
    return len(enc.encode(text))


def layout_aware_chunking(
    markdown: str,
    source: str = "doc",
    max_tokens: int = config.CHUNK_SIZE,
) -> List[Dict]:
    """
    Splits DocLing markdown by headings, keeping tables intact.
    Returns list of {text, metadata} dicts.
    """
    enc = tiktoken.get_encoding("cl100k_base")

    def _split_table(header_lines: List[str], data_lines: List[str]) -> tuple:
        """Detect header rows vs data rows in a markdown table."""
        header, data = [], []
        found_sep = False
        for ln in header_lines + data_lines:
            if not found_sep:
                header.append(ln)
                if re.match(r"^\|[-| :]+\|", ln):
                    found_sep = True
            else:
                data.append(ln)
        return header, data

    chunks: List[Dict] = []
    section = "Введение"
    buf = ""
    idx = 0

    # Split on top-level and second-level headings
    blocks = re.split(r"(?=^#{1,3} )", markdown, flags=re.MULTILINE)

    for block in blocks:
        if not block.strip():
            continue

        # Update current section name
        heading_match = re.match(r"^(#{1,3})\s+(.+)", block)
        if heading_match:
            section = heading_match.group(2).strip()

        lines = block.splitlines()
        table_lines: List[str] = []
        in_table = False

        for line in lines:
            is_table_row = line.strip().startswith("|")

            if is_table_row:
                in_table = True
                table_lines.append(line)
            else:
                if in_table:
                    # Flush table block
                    table_text = "\n".join(table_lines)
                    if _count_tokens(buf + "\n" + table_text, enc) <= max_tokens:
                        buf = (buf + "\n" + table_text).strip()
                    else:
                        if buf.strip():
                            chunks.append({
                                "text": buf.strip(),
                                "metadata": {"source": source, "section": section, "chunk_id": idx},
                            })
                            idx += 1
                        buf = table_text
                    table_lines = []
                    in_table = False

                if _count_tokens(buf + "\n" + line, enc) <= max_tokens:
                    buf = (buf + "\n" + line).strip()
                else:
                    if buf.strip():
                        chunks.append({
                            "text": buf.strip(),
                            "metadata": {"source": source, "section": section, "chunk_id": idx},
                        })
                        idx += 1
                    buf = line.strip()

        # Flush remaining table
        if table_lines:
            table_text = "\n".join(table_lines)
            if _count_tokens(buf + "\n" + table_text, enc) <= max_tokens:
                buf = (buf + "\n" + table_text).strip()
            else:
                if buf.strip():
                    chunks.append({
                        "text": buf.strip(),
                        "metadata": {"source": source, "section": section, "chunk_id": idx},
                    })
                    idx += 1
                buf = table_text

    if buf.strip():
        chunks.append({
            "text": buf.strip(),
            "metadata": {"source": source, "section": section, "chunk_id": idx},
        })

    return chunks


# ---------------------------------------------------------------------------
# ChromaDB vector store
# ---------------------------------------------------------------------------

def build_vectorstore(chunks: List[Dict], collection_name: str = config.CHROMA_COLLECTION):
    """Embed chunks and store in ChromaDB. Returns the collection."""
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))

    # Drop + recreate for a clean build
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    ef = OpenAIEmbeddingFunction(
        api_key=config.OPENAI_API_KEY,
        model_name=config.EMBEDDING_MODEL,
    )
    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[f"chunk_{c['metadata']['chunk_id']}" for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )
        print(f"  Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks", end="\r")

    print(f"\n  Done. Collection '{collection_name}' has {collection.count()} chunks.")
    return collection


def get_vectorstore(collection_name: str = config.CHROMA_COLLECTION):
    """Load existing ChromaDB collection."""
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    ef = OpenAIEmbeddingFunction(
        api_key=config.OPENAI_API_KEY,
        model_name=config.EMBEDDING_MODEL,
    )
    return client.get_collection(name=collection_name, embedding_function=ef)


def get_langchain_retriever(top_k: int = config.TOP_K):
    """Returns a LangChain-compatible Chroma retriever."""
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )
    vectorstore = Chroma(
        collection_name=config.CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def run_ingestion():
    print("=== Ingestion Pipeline ===")
    print("Step 1: Parse PDF with DocLing")
    markdown = parse_pdf(config.PDF_PATH)
    print(f"  Markdown length: {len(markdown):,} chars")

    print("Step 2: Layout-aware chunking")
    chunks = layout_aware_chunking(markdown, source="bayan_sulu_2024")
    print(f"  Total chunks: {len(chunks)}")
    avg_len = sum(len(c["text"]) for c in chunks) / max(len(chunks), 1)
    print(f"  Avg chunk length: {avg_len:.0f} chars")

    print("Step 3: Build ChromaDB vector store")
    build_vectorstore(chunks)
    print("=== Ingestion complete ===")


if __name__ == "__main__":
    run_ingestion()
