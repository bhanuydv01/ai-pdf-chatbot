"""RAG engine for PDF parsing, chunking, FAISS indexing, retrieval, and Gemini streaming."""

from dataclasses import dataclass
from typing import BinaryIO, Dict, Iterator, List, Optional, Tuple
import re

import faiss
import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError


CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 4
EMBED_BATCH_SIZE = 50

SYSTEM_INSTRUCTION = """You are a precise, helpful document assistant.
Answer the user's question using ONLY the provided PDF context excerpts below.

Strict grounding rules:
1. Base every claim strictly on the provided excerpts. Do not use outside knowledge or invent facts.
2. If the provided excerpts do not contain enough information to answer the question, clearly say:
   "I couldn't find the answer to that in the uploaded PDFs."
   and briefly note what is missing if helpful.
3. When answering, cite the document name and page number(s) naturally (for example: "According to report.pdf (Page 3)...").
4. Keep your response clear, well-structured, and concise."""


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be parsed or contains no extractable text."""


class MissingAPIKeyError(Exception):
    """Raised when the Gemini API key is missing or blank."""


class GeminiRateLimitError(Exception):
    """Raised when Gemini API rate or quota limits are exceeded."""


class GeminiAPIError(Exception):
    """Raised for non-rate-limit Gemini API failures."""


@dataclass
class DocumentChunk:
    """Represents a single chunk of text extracted from a specific PDF page."""

    text: str
    source: str
    page: int
    chunk_index: int


@dataclass
class VectorStore:
    """In-memory FAISS vector index paired with its source document chunks."""

    index: faiss.IndexFlatIP
    chunks: List[DocumentChunk]


def get_genai_client(api_key: str) -> genai.Client:
    """Create an authenticated Google GenAI client."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise MissingAPIKeyError(
            "A Gemini API key is required. Add GEMINI_API_KEY to your .env file, "
            "Streamlit Secrets, or enter it in the sidebar."
        )
    return genai.Client(api_key=cleaned_key)


def _normalize_page_text(text: str) -> str:
    """Collapse noisy whitespace while preserving paragraph boundaries."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_pdf(
    file_obj: BinaryIO, filename: str
) -> List[Tuple[int, str]]:
    """Extract (1-based page_number, text) tuples from a PDF file object."""
    try:
        file_obj.seek(0)
        reader = PdfReader(file_obj)
    except (PdfReadError, Exception) as exc:
        raise PDFProcessingError(
            f"Could not read '{filename}'. The file may be corrupted or not a valid PDF ({exc})."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except Exception as exc:
            raise PDFProcessingError(
                f"'{filename}' is password-protected and cannot be read."
            ) from exc
        if decrypt_result == 0:
            raise PDFProcessingError(
                f"'{filename}' is encrypted and requires a password."
            )

    try:
        total_pages = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise PDFProcessingError(
            f"'{filename}' is encrypted and cannot be decrypted."
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(
            f"Failed to inspect pages in '{filename}': {exc}"
        ) from exc

    if total_pages == 0:
        raise PDFProcessingError(f"'{filename}' has 0 pages.")

    extracted_pages: List[Tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except FileNotDecryptedError as exc:
            raise PDFProcessingError(
                f"'{filename}' is encrypted and cannot be decrypted."
            ) from exc
        except Exception as exc:
            raise PDFProcessingError(
                f"Failed to extract text from '{filename}' (page {page_num}): {exc}"
            ) from exc

        cleaned = _normalize_page_text(raw_text)
        if cleaned:
            extracted_pages.append((page_num, cleaned))

    if not extracted_pages:
        raise PDFProcessingError(
            f"'{filename}' contains no extractable text. It may be empty or a scanned image PDF."
        )

    return extracted_pages


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping character chunks aligned near natural boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)
    separators = ("\n\n", "\n", ". ", " ")
    min_break_pos = max(1, int(chunk_size * 0.5))

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            window = cleaned[start:end]
            split_offset = -1
            for sep in separators:
                pos = window.rfind(sep)
                if pos >= min_break_pos:
                    split_offset = pos + len(sep)
                    break
            if split_offset > 0:
                end = start + split_offset

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pdf_pages(
    pages: List[Tuple[int, str]],
    filename: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[DocumentChunk]:
    """Convert extracted PDF pages into DocumentChunk records preserving page numbers."""
    doc_chunks: List[DocumentChunk] = []
    chunk_counter = 0
    for page_num, page_text in pages:
        for text_piece in chunk_text(page_text, chunk_size, chunk_overlap):
            doc_chunks.append(
                DocumentChunk(
                    text=text_piece,
                    source=filename,
                    page=page_num,
                    chunk_index=chunk_counter,
                )
            )
            chunk_counter += 1
    return doc_chunks


def _handle_genai_api_error(exc: genai_errors.APIError) -> Exception:
    """Map google-genai APIError instances to user-friendly domain exceptions."""
    message = str(exc)
    status_code = getattr(exc, "code", None)
    upper_msg = message.upper()

    if (
        status_code == 429
        or "RESOURCE_EXHAUSTED" in upper_msg
        or "RATE LIMIT" in upper_msg
        or "QUOTA" in upper_msg
    ):
        return GeminiRateLimitError(
            "Gemini API rate limit or free-tier quota exceeded. "
            "Please wait a minute and try again."
        )

    if (
        status_code in (401, 403)
        or "API_KEY_INVALID" in upper_msg
        or "INVALID_ARGUMENT" in upper_msg
        and "API KEY" in upper_msg
    ):
        return GeminiAPIError(
            "Invalid or unauthorized Gemini API key. Please verify your GEMINI_API_KEY."
        )

    return GeminiAPIError(f"Gemini API error: {message}")


def embed_texts(
    client: genai.Client,
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = EMBED_BATCH_SIZE,
) -> np.ndarray:
    """Generate L2-normalized float32 embeddings using Gemini embeddings."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    all_vectors: List[List[float]] = []
    config = types.EmbedContentConfig(task_type=task_type)

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=config,
            )
        except genai_errors.APIError as exc:
            raise _handle_genai_api_error(exc) from exc
        except Exception as exc:
            raise GeminiAPIError(f"Failed to generate embeddings: {exc}") from exc

        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(batch):
            raise GeminiAPIError(
                "Unexpected embedding response size from Gemini API."
            )
        for item in embeddings:
            all_vectors.append(list(item.values))

    matrix = np.asarray(all_vectors, dtype=np.float32)
    faiss.normalize_L2(matrix)
    return matrix


def build_faiss_index(
    client: genai.Client, chunks: List[DocumentChunk]
) -> VectorStore:
    """Embed document chunks and store them in an in-memory FAISS cosine index."""
    if not chunks:
        raise PDFProcessingError("No text chunks were generated from the uploaded PDFs.")

    texts = [chunk.text for chunk in chunks]
    embeddings = embed_texts(client, texts, task_type="RETRIEVAL_DOCUMENT")
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return VectorStore(index=index, chunks=chunks)


def retrieve_relevant_chunks(
    client: genai.Client,
    vector_store: VectorStore,
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> List[Tuple[DocumentChunk, float]]:
    """Retrieve the top_k most similar chunks from FAISS for a user query."""
    if not vector_store.chunks or vector_store.index.ntotal == 0:
        return []

    query_vec = embed_texts(client, [query], task_type="RETRIEVAL_QUERY")
    k = min(top_k, len(vector_store.chunks))
    scores, indices = vector_store.index.search(query_vec, k)

    results: List[Tuple[DocumentChunk, float]] = []
    for score, idx in zip(scores[0], indices[0]):
        if 0 <= idx < len(vector_store.chunks):
            results.append((vector_store.chunks[idx], float(score)))
    return results


def _format_context(retrieved_chunks: List[Tuple[DocumentChunk, float]]) -> str:
    """Format retrieved chunks with filename and page metadata for prompt grounding."""
    sections: List[str] = []
    for idx, (chunk, _score) in enumerate(retrieved_chunks, start=1):
        sections.append(
            f"[Excerpt {idx} | File: {chunk.source} | Page {chunk.page}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(sections)


def _format_history(
    chat_history: Optional[List[Dict[str, str]]], max_turns: int = 6
) -> str:
    """Format recent chat turns to support follow-up questions."""
    if not chat_history:
        return ""
    recent = chat_history[-max_turns:]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def stream_rag_response(
    client: genai.Client,
    question: str,
    retrieved_chunks: List[Tuple[DocumentChunk, float]],
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Iterator[str]:
    """Stream a grounded answer from Gemini 2.5 Flash given retrieved PDF chunks."""
    context_block = _format_context(retrieved_chunks)
    history_block = _format_history(chat_history)

    prompt_parts = [f"PDF Context Excerpts:\n{context_block}"]
    if history_block:
        prompt_parts.append(f"Recent Conversation:\n{history_block}")
    prompt_parts.append(f"Current Question:\n{question}")

    full_prompt = "\n\n====================\n\n".join(prompt_parts)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.2,
    )

    try:
        stream = client.models.generate_content_stream(
            model=CHAT_MODEL,
            contents=full_prompt,
            config=config,
        )
        for chunk in stream:
            candidates = getattr(chunk, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None):
                parts = getattr(candidates[0].content, "parts", None) or []
                for part in parts:
                    if getattr(part, "thought", False):
                        continue
                    part_text = getattr(part, "text", None)
                    if part_text:
                        yield part_text
            else:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
    except genai_errors.APIError as exc:
        raise _handle_genai_api_error(exc) from exc
    except Exception as exc:
        raise GeminiAPIError(f"Failed while streaming Gemini response: {exc}") from exc
