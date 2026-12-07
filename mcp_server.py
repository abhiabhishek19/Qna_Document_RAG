"""
mcp_server.py
-------------
Model Context Protocol (MCP) server exposing session-isolated ChromaDB
document stores and session metadata as standardized MCP Tools & Resources.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np

try:
    from mcp.server.fastmcp import FastMCP as MCPApp
except ImportError:
    try:
        from fastmcp import FastMCP as MCPApp
    except ImportError:
        from mcp.server.mcpserver import MCPServer as MCPApp

from session_manager import (
    get_active_session_id,
    get_session,
    get_session_db_dir,
    list_sessions,
)

mcp = MCPApp("CRAG-Document-Assistant")


def _resolve_collection_name(client: chromadb.PersistentClient) -> str:
    """Auto-detects the Chroma collection name created by the Streamlit app."""
    try:
        collections = client.list_collections()
        if collections:
            first = collections[0]
            return first if isinstance(first, str) else getattr(first, "name", "langchain")
    except Exception:
        pass
    return "langchain"


def _mmr_select(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    top_k: int,
    lambda_mult: float = 0.5,
) -> List[int]:
    """Maximal Marginal Relevance (MMR) selection for diverse, non-redundant chunks."""
    num_docs = len(doc_vecs)
    if num_docs == 0:
        return []

    k = min(top_k, num_docs)
    q_norm = np.linalg.norm(query_vec)
    q = query_vec / q_norm if q_norm > 0 else query_vec

    d_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    d_norms[d_norms == 0] = 1.0
    d = doc_vecs / d_norms

    sim_to_query = d @ q
    selected: List[int] = [int(np.argmax(sim_to_query))]

    while len(selected) < k:
        sim_to_selected = np.max(d @ d[selected].T, axis=1)
        mmr_scores = lambda_mult * sim_to_query - (1.0 - lambda_mult) * sim_to_selected
        mmr_scores[selected] = -np.inf
        selected.append(int(np.argmax(mmr_scores)))

    return selected


def _tfidf_rank(query: str, docs: List[str], top_k: int) -> List[int]:
    """Pure-Python TF-IDF cosine similarity fallback (zero native DLL dependencies)."""
    if not docs:
        return []

    tokenize = lambda text: re.findall(r"\b\w+\b", text.lower())
    q_tokens = tokenize(query)
    doc_tokens_list = [tokenize(d) for d in docs]
    if not q_tokens:
        return list(range(min(top_k, len(docs))))

    n_docs = len(docs)
    df: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        df.update(set(tokens))

    q_tf = Counter(q_tokens)
    scores: List[tuple[float, int]] = []
    for idx, tokens in enumerate(doc_tokens_list):
        if not tokens:
            scores.append((0.0, idx))
            continue
        d_tf = Counter(tokens)
        dot = 0.0
        q_norm = 0.0
        d_norm = 0.0
        for term, cnt in q_tf.items():
            idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
            w_q = cnt * idf
            q_norm += w_q * w_q
            if term in d_tf:
                dot += w_q * (d_tf[term] * idf)
        for term, cnt in d_tf.items():
            idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
            w_d = cnt * idf
            d_norm += w_d * w_d
        denom = math.sqrt(q_norm) * math.sqrt(d_norm)
        score = (dot / denom) if denom > 0 else 0.0
        scores.append((score, idx))

    scores.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in scores[: min(top_k, len(docs))]]


@mcp.tool()
def list_document_sessions() -> str:
    """Lists all chat sessions and their indexed document metadata."""
    sessions = list_sessions()
    summary: List[Dict[str, Any]] = [
        {
            "session_id": s.get("id"),
            "title": s.get("title"),
            "filename": s.get("filename"),
            "chunk_count": s.get("chunk_count", 0),
            "db_ready": s.get("db_ready", False),
            "updated_at": s.get("updated_at"),
        }
        for s in sessions
    ]
    return json.dumps(
        {
            "active_session_id": get_active_session_id(),
            "total_sessions": len(summary),
            "sessions": summary,
        },
        indent=2,
    )


@mcp.tool()
def get_session_details(session_id: Optional[str] = None) -> str:
    """
    Retrieves metadata and recent conversation context for a specific session.
    Defaults to the active session if session_id is omitted.
    """
    target_id = session_id or get_active_session_id()
    session = get_session(target_id)
    if not session:
        return json.dumps({"error": f"Session '{target_id}' not found."})

    return json.dumps(
        {
            "session_id": session.get("id"),
            "title": session.get("title"),
            "filename": session.get("filename"),
            "chunk_count": session.get("chunk_count", 0),
            "db_ready": session.get("db_ready", False),
            "recent_turns": session.get("chat_history", [])[-4:],
        },
        indent=2,
    )


@mcp.tool()
def search_session_documents(
    query: str,
    session_id: Optional[str] = None,
    top_k: int = 4,
) -> str:
    """
    Performs semantic MMR search over an isolated session's ChromaDB vector store.
    Defaults to the active session if session_id is not provided.
    """
    target_id = session_id or get_active_session_id()
    session = get_session(target_id)

    if not session:
        return json.dumps({"error": f"Session '{target_id}' not found."})

    if not session.get("db_ready"):
        return json.dumps(
            {
                "session_id": target_id,
                "filename": session.get("filename"),
                "matches": [],
                "message": "No indexed document found in this session. Upload and index a file in the UI first.",
            },
            indent=2,
        )

    db_dir = get_session_db_dir(target_id)
    if not os.path.exists(db_dir):
        return json.dumps({"error": f"Vector store directory missing for session '{target_id}'."})

    client = chromadb.PersistentClient(path=db_dir)
    collection_name = _resolve_collection_name(client)
    collection = client.get_collection(name=collection_name)

    total_docs = collection.count()
    if total_docs == 0:
        return json.dumps(
            {
                "session_id": target_id,
                "filename": session.get("filename"),
                "query": query,
                "matches": [],
            },
            indent=2,
        )

    docs_list: List[str] = []
    metas_list: List[Dict[str, Any]] = []
    selected_indices: List[int] = []

    try:
        with contextlib.redirect_stdout(sys.stderr):
            n_fetch = min(max(top_k * 2, 10), total_docs)
            raw = collection.query(
                query_texts=[query],
                n_results=n_fetch,
                include=["documents", "metadatas", "embeddings"],
            )
            docs_list = (raw.get("documents") or [[]])[0]
            metas_list = (raw.get("metadatas") or [[]])[0]
            embs_raw = (raw.get("embeddings") or [[]])[0]

            if embs_raw is not None and len(embs_raw) > 0:
                ef = getattr(collection, "_embedding_function", None)
                if ef is not None:
                    q_vec = np.asarray(ef([query])[0], dtype=np.float32)
                    d_vecs = np.asarray(embs_raw, dtype=np.float32)
                    selected_indices = _mmr_select(q_vec, d_vecs, top_k=top_k, lambda_mult=0.5)
                else:
                    selected_indices = list(range(min(top_k, len(docs_list))))
            else:
                selected_indices = list(range(min(top_k, len(docs_list))))
    except Exception:
        # Pure-Python TF-IDF fallback if local ONNX DLLs are blocked by OS policy
        stored = collection.get(include=["documents", "metadatas"])
        docs_list = stored.get("documents") or []
        metas_list = stored.get("metadatas") or []
        selected_indices = _tfidf_rank(query, docs_list, top_k=top_k)

    formatted_results = []
    for rank, idx in enumerate(selected_indices, start=1):
        meta = metas_list[idx] if idx < len(metas_list) and metas_list[idx] else {}
        formatted_results.append(
            {
                "rank": rank,
                "source": meta.get("source", session.get("filename", "unknown")),
                "section": meta.get("Header_1")
                or meta.get("Header_2")
                or meta.get("page", "N/A"),
                "content": docs_list[idx],
            }
        )

    return json.dumps(
        {
            "session_id": target_id,
            "filename": session.get("filename"),
            "query": query,
            "matches": formatted_results,
        },
        indent=2,
    )


@mcp.resource("sessions://active")
def active_session_resource() -> str:
    """Exposes the currently active chat session metadata as an MCP resource."""
    return get_session_details(get_active_session_id())


if __name__ == "__main__":
    mcp.run()
