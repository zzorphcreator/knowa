import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from knowa.api.routes.admin import router as admin_router
from knowa.api.routes.query import router as query_router
from knowa.storage.db import run_migrations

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


@app.on_event("startup")
async def startup():
    run_migrations()


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}
