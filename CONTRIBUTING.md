# Contributing to Knowa

## Development setup

```bash
git clone https://github.com/<your-fork>/knowa
cd knowa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install markdownify          # unlocks Confluence connector tests
pip install -e ".[dev]"          # registers `knowa` CLI + installs pytest
cp .env.example .env             # fill in DATABASE_URL and OPENAI_API_KEY
docker compose up -d             # start PostgreSQL + pgvector
```

## Running tests

```bash
# Unit tests — no external dependencies, runs in ~3 seconds
pytest tests/unit/ -v

# Integration tests — requires docker compose up -d
TEST_DATABASE_URL=postgresql://knowa:knowa@localhost:5432/knowa_test \
OPENAI_API_KEY=sk-anything API_KEY=test \
pytest tests/integration/ -v
```

See the [Running tests](README.md#running-tests) section in the README for E2E test setup.

## Pull request process

1. Fork the repo and create a branch from `main`
2. Keep PRs focused — one feature or fix per PR
3. Add or update tests for any behaviour you change
4. Make sure `pytest tests/unit/ -v` passes before opening the PR
5. Fill in the PR template — describe what changed and why
6. PRs require one review from a maintainer before merging

## Commit messages

Use the imperative mood and a short subject line:

```
Add source dropdown to Ask tab
Fix token savings calculation for empty corpus
Update README with token savings analysis
```

No ticket numbers or emoji required.

## Code style

No formatter is enforced yet. Follow the style of the surrounding code:

- 4-space indentation, double quotes for strings in HTML/JS, single quotes in Python
- Type annotations on all public function signatures
- No comments explaining *what* the code does — only *why* when non-obvious

## Areas open for contribution

- **PyPI packaging** — several blockers documented in `README.md` under "PyPI publishing" in `CLAUDE.md`
- **New source connectors** — implement the `WikiSource` ABC in `knowa/connectors/`
- **Embedder backends** — implement the `Embedder` protocol in `knowa/embedders/`
- **Graph backend improvements** — Neo4j and LadybugDB backends in `knowa/storage/`
- **Test coverage** — integration tests for the API routes are thin

## Questions

Open a [GitHub Discussion](../../discussions) for design questions or ideas before starting
large PRs. Bug reports and feature requests go in [Issues](../../issues).
