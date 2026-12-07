import asyncio
import json
import threading
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from knowa.api.middleware.auth import require_api_key
from knowa.exceptions import EmbeddingMismatchError
from knowa.retrieval.hybrid import query as hybrid_query
from knowa.retrieval.hybrid import stream_query as hybrid_stream_query
from knowa.storage.index_metadata import validate_embedding_compat

router = APIRouter()

ResponseMode = Literal["answer_only", "with_citations", "with_chunks", "full"]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    response_mode: ResponseMode = "with_citations"
    source_id: str | None = None


class Citation(BaseModel):
    page_id: str
    title: str
    url: str | None
    source_type: str | None


class ChunkResult(BaseModel):
    content: str
    score: float | None
    page_id: str | None


class TokenStats(BaseModel):
    context_tokens_used: int
    full_content_tokens: int
    saved_tokens: int
    savings_pct: int


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation] | None = None
    chunks: list[ChunkResult] | None = None
    token_stats: TokenStats | None = None


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    _: str = Depends(require_api_key),
) -> QueryResponse:
    try:
        result = hybrid_query(
            question=request.question,
            response_mode=request.response_mode,
            source_id=request.source_id,
        )
    except EmbeddingMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    ts = result.get("token_stats")
    return QueryResponse(
        answer=result["answer"],
        citations=[Citation(**c) for c in result.get("citations", [])] or None,
        chunks=[ChunkResult(**c) for c in result.get("chunks", [])] or None,
        token_stats=TokenStats(**ts) if ts else None,
    )


@router.post("/query/stream")
async def query_stream_endpoint(
    request: QueryRequest,
    _: str = Depends(require_api_key),
) -> StreamingResponse:
    """
    SSE streaming endpoint. Events:
      data: {"type": "token", "text": "..."}
      data: {"type": "done", "answer": "...", "citations": [...], "token_stats": {...}}

    The sync OpenAI generator runs in a background thread so it never blocks the
    async event loop (which would freeze other API requests while streaming).
    """
    # Validate eagerly so a mismatch returns HTTP 409 instead of a 200 stream
    # carrying an error event.
    try:
        validate_embedding_compat(None)
    except EmbeddingMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    async def generate_sse():
        loop = asyncio.get_event_loop()
        q: asyncio.Queue = asyncio.Queue()

        def run_in_thread():
            try:
                for item in hybrid_stream_query(
                    question=request.question,
                    response_mode=request.response_mode,
                    source_id=request.source_id,
                ):
                    asyncio.run_coroutine_threadsafe(q.put(item), loop).result()
            except Exception as exc:
                asyncio.run_coroutine_threadsafe(q.put(exc), loop).result()
            finally:
                asyncio.run_coroutine_threadsafe(q.put(None), loop).result()

        thread = threading.Thread(target=run_in_thread, daemon=True)
        thread.start()

        while True:
            item = await q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                yield f"data: {json.dumps({'type': 'error', 'message': str(item)})}\n\n"
                break
            if isinstance(item, str):
                yield f"data: {json.dumps({'type': 'token', 'text': item})}\n\n"
            else:
                meta = {k: v for k, v in item.items() if k != "_final"}
                meta["type"] = "done"
                yield f"data: {json.dumps(meta)}\n\n"

    return StreamingResponse(generate_sse(), media_type="text/event-stream")
