"""
RAG engine for the MiLifestyle Marketing Global Pvt. Ltd. Streamlit chatbot.

Uses:
- Embeddings: OpenAI `text-embedding-3-small`
- Vector Store: FAISS (in-memory index built from the hardcoded 3-page document)
- LLM: DeepSeek `deepseek-chat`
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# Prevent OpenMP duplicate library errors with FAISS on Windows/macOS
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_data import DOCUMENT_PAGES

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "deepseek-chat"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

RAG_SYSTEM_PROMPT = """You are the official MiLifestyle Marketing Global Pvt. Ltd. Handbook Assistant.

Your task is to answer the user's question strictly and exclusively using the retrieved context excerpts from the 3-page MiLifestyle reference document below.

Rules you MUST follow:
1. Ground every single statement in the provided context excerpts. Do NOT add outside knowledge, assumptions, or general Direct Selling facts not stated in the excerpts.
2. Cite the exact page and chunk ID inline for every fact or rule you state, e.g., [Page 2, P2-C2].
3. If the answer is partially in the excerpts, answer only the supported part and clearly state what is missing from the document.
4. If the answer is not contained in the excerpts at all, respond with:
   "I cannot find this information in the provided 3-page MiLifestyle document."
5. Keep the answer clear, structured, and concise."""

RAG_HUMAN_PROMPT = """CONTEXT EXCERPTS FROM THE 3-PAGE DOCUMENT:
{context}

USER QUESTION:
{question}

Grounded Answer (with [Page X, PX-CY] citations):"""


@dataclass
class RetrievedChunk:
    chunk_id: str
    page: int
    section: str
    score: float
    content: str


@dataclass
class RAGResponse:
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    embedding_model: str = EMBEDDING_MODEL
    llm_model: str = LLM_MODEL


def resolve_api_keys(
    st_secrets: Optional[Any] = None,
    override_openai: str = "",
    override_deepseek: str = "",
) -> Tuple[str, str]:
    """Resolve OpenAI and DeepSeek API keys from overrides, env/.env, or Streamlit secrets."""
    load_dotenv(override=False)

    def _read_secret(name: str) -> str:
        val = os.getenv(name, "").strip()
        if val:
            return val
        if st_secrets is not None:
            try:
                secret_val = st_secrets.get(name, "")
                if secret_val:
                    return str(secret_val).strip()
            except Exception:
                pass
        return ""

    openai_key = override_openai.strip() or _read_secret("OPENAI_API_KEY")
    deepseek_key = override_deepseek.strip() or _read_secret("DEEPSEEK_API_KEY")

    if deepseek_key == "your_deepseek_api_key_here":
        deepseek_key = ""
    if openai_key == "your_openai_api_key_here":
        openai_key = ""

    return openai_key, deepseek_key


def build_document_chunks(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Split the hardcoded 3-page document into metadata-tagged LangChain Documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[Document] = []
    for page in DOCUMENT_PAGES:
        base_doc = Document(
            page_content=page.content.strip(),
            metadata={
                "page": page.page_number,
                "title": page.title,
                "section": page.section,
            },
        )
        page_chunks = splitter.split_documents([base_doc])
        for idx, chunk in enumerate(page_chunks, start=1):
            chunk.metadata["chunk_id"] = f"P{page.page_number}-C{idx}"
            chunk.metadata["chunk_index_on_page"] = idx
            all_chunks.append(chunk)

    return all_chunks


def build_faiss_index(
    openai_api_key: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> Tuple[FAISS, List[Document]]:
    """Embed the 3-page document chunks with text-embedding-3-small and index in FAISS."""
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is required to generate embeddings with text-embedding-3-small.")

    chunks = build_document_chunks(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, chunks


def format_retrieved_context(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks cleanly with page and chunk IDs for strict citation."""
    blocks = []
    for item in chunks:
        blocks.append(
            f"[{item.chunk_id} | Page {item.page} | Section: {item.section}]\n{item.content}"
        )
    return "\n\n---\n\n".join(blocks)


def ask_rag(
    vectorstore: FAISS,
    question: str,
    deepseek_api_key: str,
    top_k: int = 4,
    temperature: float = 0.0,
    max_tokens: int = 800,
) -> RAGResponse:
    """Retrieve top-k chunks from FAISS and generate a grounded answer via deepseek-chat."""
    if not deepseek_api_key:
        raise ValueError("DEEPSEEK_API_KEY is required to query deepseek-chat.")

    results = vectorstore.similarity_search_with_score(question, k=top_k)
    retrieved: List[RetrievedChunk] = []
    for doc, score in results:
        retrieved.append(
            RetrievedChunk(
                chunk_id=str(doc.metadata.get("chunk_id", "UNKNOWN")),
                page=int(doc.metadata.get("page", 0)),
                section=str(doc.metadata.get("section", "")),
                score=float(score),
                content=doc.page_content,
            )
        )

    context_text = format_retrieved_context(retrieved)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", RAG_HUMAN_PROMPT),
        ]
    )
    llm = ChatDeepSeek(
        model=LLM_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=deepseek_api_key,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question}).strip()

    return RAGResponse(
        answer=answer,
        retrieved_chunks=retrieved,
    )
