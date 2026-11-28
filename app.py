"""
Streamlit RAG Chatbot for Direct Selling — MiLifestyle Marketing Global Pvt. Ltd.

Uses:
- OpenAI `text-embedding-3-small` for embeddings
- FAISS for vector similarity search over a hardcoded 3-page document
- DeepSeek `deepseek-chat` for strictly grounded answers
"""

import hashlib
import re
from typing import List

import streamlit as st

from document_data import DOCUMENT_PAGES, DOCUMENT_TITLE, SAMPLE_QUESTIONS
from rag_engine import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    RAGResponse,
    ask_rag,
    build_document_chunks,
    build_faiss_index,
    resolve_api_keys,
)

st.set_page_config(
    page_title="MiLifestyle RAG Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Indexing 3-page MiLifestyle document into FAISS...")
def get_cached_vectorstore(openai_key_hash: str, openai_api_key: str):
    """Build and cache the FAISS vector store once per OpenAI key."""
    _ = openai_key_hash  # explicit cache key component
    return build_faiss_index(openai_api_key=openai_api_key)


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def render_retrieved_chunks(chunks: List[dict]) -> None:
    """Display retrieved FAISS chunks under an assistant reply for grounding verification."""
    if not chunks:
        return
    with st.expander(f"Grounding Check: View {len(chunks)} Retrieved FAISS Chunks", expanded=False):
        st.caption(
            "These exact passages were retrieved from FAISS using `text-embedding-3-small` "
            "and passed to `deepseek-chat`. Lower L2 distance indicates a closer semantic match."
        )
        for rank, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"**#{rank} — `{chunk['chunk_id']}` | Page {chunk['page']} "
                f"({chunk['section']}) | L2 Distance: `{chunk['score']:.4f}`**"
            )
            st.code(chunk["content"], language="text")


def render_document_explorer(all_chunks) -> None:
    """Render the full 3-page source document, search tool, and FAISS chunk inspector."""
    st.subheader(DOCUMENT_TITLE)
    st.info(
        "Use this viewer to inspect the exact 3-page hardcoded document and verify that every "
        "chatbot answer is 100% grounded in the source text."
    )

    col_search, col_filter = st.columns([2, 1])
    with col_search:
        search_term = st.text_input(
            "Search inside the 3-page document",
            placeholder="Type a keyword, e.g., Star Gold, 2,10,000, buyback, TDS, Indiagro...",
        ).strip()
    with col_filter:
        page_filter = st.selectbox(
            "Page View",
            options=["All 3 Pages", "Page 1", "Page 2", "Page 3"],
        )

    if search_term:
        st.markdown(f"#### Search Matches for `{search_term}`")
        matches_found = 0
        pattern = re.compile(re.escape(search_term), re.IGNORECASE)
        for page in DOCUMENT_PAGES:
            matching_lines = [
                line.strip()
                for line in page.content.splitlines()
                if line.strip() and pattern.search(line)
            ]
            if matching_lines:
                matches_found += len(matching_lines)
                st.markdown(f"**Page {page.page_number} — {page.section}**")
                for line in matching_lines:
                    st.markdown(f"- {line}")
        if matches_found == 0:
            st.warning(
                f"No exact match for `{search_term}` in the 3-page document. "
                "If it is absent here, the chatbot should refuse to invent it."
            )
        st.divider()

    view_mode = st.radio(
        "Inspection Mode",
        options=["Full Pages (3 Pages)", "Indexed FAISS Chunks"],
        horizontal=True,
    )

    if view_mode == "Full Pages (3 Pages)":
        for page in DOCUMENT_PAGES:
            if page_filter != "All 3 Pages" and page_filter != f"Page {page.page_number}":
                continue
            word_count = len(page.content.split())
            with st.container(border=True):
                st.markdown(f"### {page.title}")
                st.caption(
                    f"Page {page.page_number} of 3 | Section: {page.section} | "
                    f"{word_count} words | {len(page.content)} characters"
                )
                st.text(page.content)
    else:
        st.caption(
            f"Text splitter settings: `chunk_size={CHUNK_SIZE}`, `chunk_overlap={CHUNK_OVERLAP}`. "
            f"Total chunks indexed in FAISS: **{len(all_chunks)}**."
        )
        for chunk in all_chunks:
            page_num = chunk.metadata.get("page")
            if page_filter != "All 3 Pages" and page_filter != f"Page {page_num}":
                continue
            chunk_id = chunk.metadata.get("chunk_id")
            section = chunk.metadata.get("section")
            with st.container(border=True):
                st.markdown(
                    f"**`{chunk_id}`** — Page {page_num} ({section}) · "
                    f"`{len(chunk.page_content)} chars`"
                )
                st.code(chunk.page_content, language="text")


def main() -> None:
    init_session_state()

    st.title("MiLifestyle Marketing Global Pvt. Ltd. — RAG Chatbot")
    st.caption(
        f"Domain: **Direct Selling** | Embeddings: `{EMBEDDING_MODEL}` | "
        f"Vector DB: **FAISS** | LLM: `{LLM_MODEL}`"
    )

    # Sidebar: Keys, RAG parameters, Stats, and Sample Questions
    with st.sidebar:
        st.header("Configuration")

        with st.expander("API Keys (Optional Override)", expanded=False):
            st.caption(
                "Keys load automatically from `.env` (local) or `st.secrets` (Streamlit Cloud). "
                "Enter keys here only to override."
            )
            override_openai = st.text_input("OPENAI_API_KEY", type="password", value="")
            override_deepseek = st.text_input("DEEPSEEK_API_KEY", type="password", value="")

        openai_key, deepseek_key = resolve_api_keys(
            st_secrets=st.secrets,
            override_openai=override_openai,
            override_deepseek=override_deepseek,
        )

        st.markdown("**Provider Status**")
        if openai_key:
            st.success(f"OpenAI Embeddings (`{EMBEDDING_MODEL}`): Ready")
        else:
            st.error("OpenAI API Key missing (`OPENAI_API_KEY`)")

        if deepseek_key:
            st.success(f"DeepSeek Chat (`{LLM_MODEL}`): Ready")
        else:
            st.error("DeepSeek API Key missing (`DEEPSEEK_API_KEY`)")

        st.divider()
        st.header("RAG Controls")
        top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=8, value=4)
        temperature = st.slider(
            "LLM Temperature",
            min_value=0.0,
            max_value=0.5,
            value=0.0,
            step=0.05,
            help="Keep at 0.0 for deterministic, strictly grounded answers.",
        )

        preview_chunks = build_document_chunks()
        st.caption(
            f"Knowledge Base: **3 pages** · **{len(preview_chunks)} chunks** "
            f"(`{CHUNK_SIZE}` chars, `{CHUNK_OVERLAP}` overlap)"
        )

        if st.button("Clear Chat History", width="stretch"):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.header("Try Interesting Questions")
        for idx, item in enumerate(SAMPLE_QUESTIONS):
            if st.button(item["label"], key=f"sample_q_{idx}", width="stretch"):
                st.session_state.pending_question = item["question"]

    # Build/fetch cached FAISS index if OpenAI key is available
    vectorstore = None
    indexed_chunks = preview_chunks
    index_error = None
    if openai_key:
        try:
            key_hash = hashlib.sha256(openai_key.encode("utf-8")).hexdigest()
            vectorstore, indexed_chunks = get_cached_vectorstore(key_hash, openai_key)
        except Exception as exc:
            index_error = str(exc)

    tab_chat, tab_docs = st.tabs(
        ["💬 RAG Chatbot", "📄 Document Explorer (3-Page Source)"]
    )

    with tab_chat:
        if index_error:
            st.error(f"Failed to initialize FAISS index with `{EMBEDDING_MODEL}`: {index_error}")
        elif not openai_key or not deepseek_key:
            st.warning(
                "Please configure both `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` via `.env`, "
                "Streamlit Cloud Secrets, or the sidebar override to start chatting. "
                "You can still inspect the 3-page document in the **Document Explorer** tab."
            )

        # Render existing chat messages
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("chunks"):
                    render_retrieved_chunks(msg["chunks"])

        # Handle chat input or sidebar sample question click
        user_prompt = st.chat_input(
            "Ask a question about MiLifestyle Marketing Global Pvt. Ltd...."
        )
        if st.session_state.pending_question:
            user_prompt = st.session_state.pending_question
            st.session_state.pending_question = None

        if user_prompt:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                if not vectorstore or not deepseek_key:
                    err_msg = (
                        "Cannot answer right now because `OPENAI_API_KEY` (for FAISS embeddings) "
                        "or `DEEPSEEK_API_KEY` (for `deepseek-chat`) is missing."
                    )
                    st.error(err_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg, "chunks": []}
                    )
                else:
                    with st.spinner("Searching FAISS and generating grounded answer..."):
                        try:
                            response: RAGResponse = ask_rag(
                                vectorstore=vectorstore,
                                question=user_prompt,
                                deepseek_api_key=deepseek_key,
                                top_k=top_k,
                                temperature=temperature,
                            )
                            st.markdown(response.answer)
                            serialized_chunks = [
                                {
                                    "chunk_id": c.chunk_id,
                                    "page": c.page,
                                    "section": c.section,
                                    "score": c.score,
                                    "content": c.content,
                                }
                                for c in response.retrieved_chunks
                            ]
                            render_retrieved_chunks(serialized_chunks)
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": response.answer,
                                    "chunks": serialized_chunks,
                                }
                            )
                        except Exception as exc:
                            err_msg = f"Error during RAG query: {exc}"
                            st.error(err_msg)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": err_msg, "chunks": []}
                            )

    with tab_docs:
        render_document_explorer(indexed_chunks)


if __name__ == "__main__":
    main()
