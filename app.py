"""Streamlit web application for chatting with uploaded PDFs using Gemini and FAISS."""

import html
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    DocumentChunk,
    GeminiAPIError,
    GeminiRateLimitError,
    MissingAPIKeyError,
    PDFProcessingError,
    build_faiss_index,
    chunk_pdf_pages,
    extract_pages_from_pdf,
    get_genai_client,
    retrieve_relevant_chunks,
    stream_rag_response,
)

load_dotenv()

st.set_page_config(
    page_title="PDF Intelligence | AI Document Assistant",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Hide Streamlit deploy button & footer clutter while keeping sidebar toggle */
[data-testid="stAppDeployButton"],
footer {
    display: none !important;
}

/* Main workspace typography & spacing */
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 5rem !important;
    max-width: 920px !important;
}

/* Header banner */
.app-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 1.1rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
}
.app-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.app-logo {
    width: 42px;
    height: 42px;
    border-radius: 10px;
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.28);
    flex-shrink: 0;
}
.app-title {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    line-height: 1.2;
}
.app-subtitle {
    margin: 0.2rem 0 0 0;
    font-size: 0.9rem;
    color: #94A3B8;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 500;
    border: 1px solid rgba(148, 163, 184, 0.2);
    background: rgba(15, 23, 42, 0.75);
    color: #CBD5E1;
    white-space: nowrap;
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.65);
}
.status-dot-idle {
    background: #64748B;
    box-shadow: none;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
.sidebar-section-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin: 0.25rem 0 0.55rem 0;
}
.key-badge {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.6rem 0.8rem;
    border-radius: 8px;
    background: rgba(16, 185, 129, 0.09);
    border: 1px solid rgba(16, 185, 129, 0.28);
    color: #A7F3D0;
    font-size: 0.83rem;
    font-weight: 500;
    margin-bottom: 0.5rem;
}
.doc-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0.7rem;
    margin-bottom: 0.4rem;
    border-radius: 8px;
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.14);
    font-size: 0.82rem;
    color: #E2E8F0;
    overflow: hidden;
}
.doc-name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-weight: 500;
}
.doc-meta {
    color: #94A3B8;
    font-size: 0.75rem;
    margin-left: 0.5rem;
    flex-shrink: 0;
}

/* Empty state onboarding */
.hero-card {
    padding: 1.75rem;
    border-radius: 14px;
    background: linear-gradient(180deg, rgba(30, 41, 59, 0.45) 0%, rgba(15, 23, 42, 0.55) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 1.25rem;
}
.hero-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #F1F5F9;
    margin: 0 0 0.4rem 0;
}
.hero-desc {
    font-size: 0.9rem;
    color: #94A3B8;
    margin: 0;
    line-height: 1.5;
}
.step-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-top: 1.2rem;
}
.step-card {
    padding: 0.95rem 1rem;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
}
.step-num {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #60A5FA;
    margin-bottom: 0.35rem;
}
.step-title {
    font-size: 0.88rem;
    font-weight: 600;
    color: #E2E8F0;
    margin: 0 0 0.25rem 0;
}
.step-text {
    font-size: 0.8rem;
    color: #94A3B8;
    margin: 0;
    line-height: 1.4;
}

/* Source citation chips & excerpts */
.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.25rem 0.6rem;
    margin: 0.15rem 0.35rem 0.35rem 0;
    border-radius: 6px;
    background: rgba(59, 130, 246, 0.12);
    border: 1px solid rgba(59, 130, 246, 0.28);
    color: #93C5FD;
    font-size: 0.78rem;
    font-weight: 500;
}
.excerpt-box {
    padding: 0.65rem 0.85rem;
    margin-top: 0.45rem;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.6);
    border-left: 3px solid #3B82F6;
    font-size: 0.82rem;
    color: #CBD5E1;
    line-height: 1.45;
}
.excerpt-header {
    font-size: 0.76rem;
    font-weight: 600;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}

/* Chat message container polish */
[data-testid="stChatMessage"] {
    padding: 0.9rem 1.05rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.1);
    background: rgba(17, 24, 39, 0.45);
    margin-bottom: 0.65rem;
}

/* Button refinement */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: all 0.15s ease !important;
}

@media (max-width: 720px) {
    .app-header {
        flex-direction: column;
        align-items: flex-start;
    }
    .step-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""

SUGGESTED_PROMPTS = [
    "Summarize the main points of the uploaded documents.",
    "What key metrics, dates, or figures are mentioned?",
    "List any action items, risks, or conclusions.",
]


def _get_configured_api_key() -> Tuple[Optional[str], Optional[str]]:
    """Resolve GEMINI_API_KEY from environment (.env) or Streamlit secrets."""
    env_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key, ".env"

    try:
        secret_key = (st.secrets.get("GEMINI_API_KEY") or "").strip()
        if secret_key:
            return secret_key, "Streamlit Secrets"
    except Exception:
        pass

    return None, None


def _init_session_state() -> None:
    """Initialize all required Streamlit session_state keys."""
    defaults: Dict[str, Any] = {
        "messages": [],
        "vector_store": None,
        "indexed_files": [],
        "file_stats": {},
        "chunk_count": 0,
        "uploader_key": 0,
        "manual_api_key": "",
        "pending_prompt": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_app_state() -> None:
    """Clear chat history, vector index, and reset the file uploader."""
    st.session_state.messages = []
    st.session_state.vector_store = None
    st.session_state.indexed_files = []
    st.session_state.file_stats = {}
    st.session_state.chunk_count = 0
    st.session_state.pending_prompt = None
    st.session_state.uploader_key += 1


def _build_source_entries(
    retrieved: List[Tuple[DocumentChunk, float]],
) -> List[Dict[str, Any]]:
    """Aggregate retrieved chunks into structured source citations."""
    pages_by_file: Dict[str, set] = defaultdict(set)
    excerpts: List[Dict[str, Any]] = []

    for chunk, score in retrieved:
        pages_by_file[chunk.source].add(chunk.page)
        snippet = chunk.text.strip().replace("\n", " ")
        if len(snippet) > 240:
            snippet = snippet[:237].rstrip() + "..."
        excerpts.append(
            {
                "source": chunk.source,
                "page": chunk.page,
                "score": score,
                "snippet": snippet,
            }
        )

    summary = [
        {"source": filename, "pages": sorted(pages)}
        for filename, pages in pages_by_file.items()
    ]
    return [{"summary": summary, "excerpts": excerpts}] if summary else []


def _render_sources(sources: List[Dict[str, Any]]) -> None:
    """Render an expandable Sources section under an assistant message."""
    if not sources:
        return

    data = sources[0]
    summary = data.get("summary", [])
    excerpts = data.get("excerpts", [])
    label = f"Sources ({len(excerpts)} excerpt{'s' if len(excerpts) != 1 else ''})"

    with st.expander(label, expanded=False):
        chips_html = ""
        for item in summary:
            pages_str = ", ".join(str(p) for p in item["pages"])
            page_label = "p." if len(item["pages"]) == 1 else "pp."
            safe_name = html.escape(item["source"])
            chips_html += (
                f'<span class="source-chip">{safe_name} &middot; '
                f"{page_label} {pages_str}</span>"
            )
        st.markdown(chips_html, unsafe_allow_html=True)

        if excerpts:
            for idx, exc in enumerate(excerpts, start=1):
                safe_src = html.escape(exc["source"])
                safe_snip = html.escape(exc["snippet"])
                st.markdown(
                    f'<div class="excerpt-box">'
                    f'<div class="excerpt-header">Excerpt {idx} &mdash; '
                    f'{safe_src} (Page {exc["page"]})</div>'
                    f"{safe_snip}</div>",
                    unsafe_allow_html=True,
                )


def _render_header() -> None:
    """Render the top application header with live index status pill."""
    if st.session_state.vector_store is not None:
        file_count = len(st.session_state.indexed_files)
        status_html = (
            '<div class="status-pill">'
            '<span class="status-dot"></span>'
            f"{file_count} PDF{'s' if file_count != 1 else ''} &middot; "
            f"{st.session_state.chunk_count} chunks indexed"
            "</div>"
        )
    else:
        status_html = (
            '<div class="status-pill">'
            '<span class="status-dot status-dot-idle"></span>'
            "No documents indexed"
            "</div>"
        )

    st.markdown(
        f"""
        <div class="app-header">
            <div class="app-brand">
                <div class="app-logo">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
                         stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                        <line x1="16" y1="13" x2="8" y2="13"/>
                        <line x1="16" y1="17" x2="8" y2="17"/>
                    </svg>
                </div>
                <div>
                    <h1 class="app-title">PDF Intelligence</h1>
                    <p class="app-subtitle">Grounded document Q&amp;A with Gemini &amp; in-memory FAISS retrieval</p>
                </div>
            </div>
            {status_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_workspace() -> None:
    """Render a clean onboarding card when no documents are indexed yet."""
    st.markdown(
        """
        <div class="hero-card">
            <p class="hero-title">Analyze and question your PDFs with verifiable citations</p>
            <p class="hero-desc">
                Upload one or more PDF files in the sidebar to build an in-memory vector index.
                Every answer is strictly grounded in retrieved document excerpts with exact page references.
            </p>
            <div class="step-grid">
                <div class="step-card">
                    <span class="step-num">Step 01</span>
                    <p class="step-title">Upload Documents</p>
                    <p class="step-text">Select single or multiple text-based PDFs from the sidebar.</p>
                </div>
                <div class="step-card">
                    <span class="step-num">Step 02</span>
                    <p class="step-title">Build Index</p>
                    <p class="step-text">Click Process Documents to extract pages, chunk, and embed.</p>
                </div>
                <div class="step-card">
                    <span class="step-num">Step 03</span>
                    <p class="step-title">Ask &amp; Verify</p>
                    <p class="step-text">Stream answers in real time and inspect exact page sources.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _handle_user_question(question: str, api_key: str) -> None:
    """Process a user prompt against the FAISS index and stream Gemini's answer."""
    if not api_key or not api_key.strip():
        st.error("Please provide your GEMINI_API_KEY in the sidebar before chatting.")
        return

    if st.session_state.vector_store is None:
        st.warning(
            "No documents are indexed yet. Upload PDFs in the sidebar and click "
            "**Process Documents** first."
        )
        return

    history_before_turn = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            client = get_genai_client(api_key)
            with st.spinner("Searching indexed documents..."):
                retrieved = retrieve_relevant_chunks(
                    client=client,
                    vector_store=st.session_state.vector_store,
                    query=question,
                    top_k=DEFAULT_TOP_K,
                )

            if not retrieved:
                answer_text = (
                    "I couldn't find any relevant excerpts in the uploaded PDFs."
                )
                st.markdown(answer_text)
                sources: List[Dict[str, Any]] = []
            else:
                answer_text = st.write_stream(
                    stream_rag_response(
                        client=client,
                        question=question,
                        retrieved_chunks=retrieved,
                        chat_history=history_before_turn,
                    )
                )
                sources = _build_source_entries(retrieved)
                _render_sources(sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                }
            )
        except MissingAPIKeyError as exc:
            st.error(str(exc))
        except GeminiRateLimitError as exc:
            st.error(str(exc))
        except GeminiAPIError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"An unexpected error occurred: {exc}")


def main() -> None:
    _init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    configured_key, key_origin = _get_configured_api_key()

    with st.sidebar:
        st.markdown(
            '<div class="sidebar-section-label">API Authentication</div>',
            unsafe_allow_html=True,
        )

        if configured_key:
            api_key = configured_key
            safe_origin = html.escape(key_origin or "environment")
            st.markdown(
                f'<div class="key-badge">'
                f'<span class="status-dot"></span>'
                f"Gemini API connected ({safe_origin})"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            api_key = st.text_input(
                "GEMINI_API_KEY",
                type="password",
                value=st.session_state.manual_api_key,
                placeholder="Paste your Gemini API key...",
                help="Create a free key at Google AI Studio (aistudio.google.com).",
            )
            st.session_state.manual_api_key = api_key
            if not api_key.strip():
                st.warning("Enter a Gemini API key to process PDFs and chat.")

        st.divider()

        st.markdown(
            '<div class="sidebar-section-label">Knowledge Base</div>',
            unsafe_allow_html=True,
        )

        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Upload one or more text-based PDF documents.",
        )

        process_clicked = st.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
        )
        reset_clicked = st.button(
            "Clear Chat / Reset",
            use_container_width=True,
        )

        if reset_clicked:
            _reset_app_state()
            st.rerun()

        if process_clicked:
            if not api_key or not api_key.strip():
                st.error("Missing Gemini API key. Please provide GEMINI_API_KEY first.")
            elif not uploaded_files:
                st.warning("Please upload at least one PDF file before processing.")
            else:
                all_chunks: List[DocumentChunk] = []
                processed_names: List[str] = []
                file_stats: Dict[str, Dict[str, int]] = {}
                warnings: List[str] = []

                with st.spinner(
                    "Extracting text, chunking pages, and generating embeddings..."
                ):
                    for uploaded in uploaded_files:
                        try:
                            pages = extract_pages_from_pdf(uploaded, uploaded.name)
                            file_chunks = chunk_pdf_pages(
                                pages=pages,
                                filename=uploaded.name,
                                chunk_size=DEFAULT_CHUNK_SIZE,
                                chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                            )
                            all_chunks.extend(file_chunks)
                            processed_names.append(uploaded.name)
                            file_stats[uploaded.name] = {
                                "pages": len(pages),
                                "chunks": len(file_chunks),
                            }
                        except PDFProcessingError as exc:
                            warnings.append(str(exc))

                    for msg in warnings:
                        st.warning(msg)

                    if not all_chunks:
                        st.error(
                            "No extractable text was found in any of the uploaded PDFs."
                        )
                    else:
                        try:
                            client = get_genai_client(api_key)
                            vector_store = build_faiss_index(client, all_chunks)
                            st.session_state.vector_store = vector_store
                            st.session_state.indexed_files = processed_names
                            st.session_state.file_stats = file_stats
                            st.session_state.chunk_count = len(all_chunks)
                            st.session_state.messages = []
                            st.session_state.pending_prompt = None
                            st.success(
                                f"Indexed {len(processed_names)} PDF(s) · "
                                f"{len(all_chunks)} chunks ready."
                            )
                        except MissingAPIKeyError as exc:
                            st.error(str(exc))
                        except GeminiRateLimitError as exc:
                            st.error(str(exc))
                        except GeminiAPIError as exc:
                            st.error(str(exc))
                        except PDFProcessingError as exc:
                            st.error(str(exc))

        if st.session_state.vector_store is not None:
            st.divider()
            st.markdown(
                '<div class="sidebar-section-label">Indexed Documents</div>',
                unsafe_allow_html=True,
            )
            for fname in st.session_state.indexed_files:
                stats = st.session_state.file_stats.get(fname, {})
                pages_n = stats.get("pages", 0)
                chunks_n = stats.get("chunks", 0)
                safe_fname = html.escape(fname)
                meta = f"{pages_n}p · {chunks_n} chunks" if pages_n else ""
                st.markdown(
                    f'<div class="doc-item">'
                    f'<span class="doc-name" title="{safe_fname}">{safe_fname}</span>'
                    f'<span class="doc-meta">{meta}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    _render_header()

    if st.session_state.vector_store is None:
        _render_empty_workspace()
    elif not st.session_state.messages:
        st.markdown(
            '<div class="hero-card">'
            '<p class="hero-title">Documents indexed and ready</p>'
            '<p class="hero-desc">Ask any question below, or start with a quick prompt:</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(len(SUGGESTED_PROMPTS))
        for idx, prompt_text in enumerate(SUGGESTED_PROMPTS):
            with cols[idx]:
                if st.button(prompt_text, key=f"suggested_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = prompt_text
                    st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(message.get("sources", []))

    typed_prompt = st.chat_input("Ask a question about your uploaded PDFs...")
    active_prompt = typed_prompt or st.session_state.pop("pending_prompt", None)
    if active_prompt:
        _handle_user_question(active_prompt, api_key)


if __name__ == "__main__":
    main()
