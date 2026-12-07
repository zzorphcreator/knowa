"""
Integration test fixtures.

Requires:
  - A running PostgreSQL instance with pgvector
  - TEST_DATABASE_URL env var (or defaults to postgres://postgres:postgres@localhost:5432/knowa_test)
  - OPENAI_API_KEY env var

Run with:
  pytest tests/integration/ -v
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import psycopg2
from unittest.mock import patch

TEST_DB_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/knowa_test"
)

# Patch settings to use the test database before any app imports
os.environ.setdefault("DATABASE_URL", TEST_DB_URL)
os.environ.setdefault("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", "sk-test"))
os.environ.setdefault("API_KEY", "test-api-key")
os.environ.setdefault("OPENAI_MODEL", "gpt-4o")
os.environ.setdefault("NOTION_API_KEY", "")


@pytest.fixture(scope="session")
def db_conn():
    """Session-scoped raw connection for setup/teardown."""
    conn = psycopg2.connect(TEST_DB_URL)
    conn.autocommit = True
    yield conn
    conn.close()


@pytest.fixture(scope="session", autouse=True)
def apply_migrations(db_conn):
    """Create schema once per test session."""
    from knowa.storage.db import run_migrations
    run_migrations()


@pytest.fixture(autouse=True)
def clean_tables(db_conn):
    """Truncate all tables before each test."""
    with db_conn.cursor() as cur:
        cur.execute("""
            TRUNCATE TABLE graph_edges, graph_nodes, chunks, pages, sync_state,
                index_metadata
            RESTART IDENTITY CASCADE
        """)
    yield


@pytest.fixture
def fixture_path():
    return os.path.join(os.path.dirname(__file__), "../fixtures")
