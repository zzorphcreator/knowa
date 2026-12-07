import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from knowa.api.routes.admin import router as admin_router
from knowa.api.routes.query import router as query_router
from knowa.storage.db import run_migrations
from knowa.storage.index_metadata import EmbeddingMismatchError, check_compatible, embedder_spec

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)

app = FastAPI(
    title="Knowa API",
    description="Hybrid RAG over organizational wikis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(query_router, tags=["Query"])
app.include_router(admin_router, tags=["Admin"])


@app.exception_handler(EmbeddingMismatchError)
async def embedding_mismatch_handler(_request, exc: EmbeddingMismatchError) -> JSONResponse:
    # A configuration conflict the operator must resolve, not a server fault.
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.on_event("startup")
async def startup():
    run_migrations()
    try:
        check_compatible(embedder_spec())
    except EmbeddingMismatchError as exc:
        # Keep serving (queries answer 409) but make a bad deploy visible at boot.
        logging.getLogger(__name__).error("%s", exc)


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}
