import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
from unittest.mock import MagicMock, patch

# Several sibling test modules stub spaCy so they import without it, and that stub stays in
# sys.modules for the rest of the run. Import order decides whether this file sees it: when
# spaCy is genuinely absent, test_graph_backend.py installs a MagicMock first (it sorts
# earlier), the import below then *succeeds* against the mock, these tests run instead of
# skipping, and every one that asserts on real entities fails with a misleading
# "spaCy extracted nothing". Probe for a real module, not just an importable name — clearing
# sys.modules["spacy"] would not help, since knowa.indexing.graph_extractor is cached too.
try:
    import spacy  # noqa: F401
    _SPACY_IS_REAL = not isinstance(spacy, MagicMock)
except ImportError:
    _SPACY_IS_REAL = False

SPACY_AVAILABLE = False
if _SPACY_IS_REAL:
    try:
        from knowa.indexing.graph_extractor import extract_graph, extract_graph_llm
        SPACY_AVAILABLE = True
    except (ImportError, OSError):
        pass

pytestmark = pytest.mark.skipif(not SPACY_AVAILABLE, reason="spaCy model not installed")

RICH_CONTENT = """
Apple and Microsoft announced a partnership in San Francisco.
Google acquired DeepMind for 500 million dollars.
Elon Musk founded SpaceX and Tesla in California.
"""

SOURCE_ID = "test-source"


# ── spaCy extraction ──────────────────────────────────────────────────────────

def test_extract_returns_nodes_and_edges():
    nodes, edges = extract_graph("page-1", SOURCE_ID, RICH_CONTENT)
    assert isinstance(nodes, list)
    assert isinstance(edges, list)


def test_nodes_have_required_fields():
    nodes, _ = extract_graph("page-1", SOURCE_ID, RICH_CONTENT)
    for node in nodes:
        assert node.id
        assert node.page_id == "page-1"
        assert node.source_id == SOURCE_ID
        assert node.label
        assert node.entity_type


def test_edges_have_required_fields():
    _, edges = extract_graph("page-1", SOURCE_ID, RICH_CONTENT)
    for edge in edges:
        assert edge.id
        assert edge.source_id
        assert edge.target_id
        assert edge.relation
        assert edge.page_id == "page-1"


def test_node_labels_are_deduplicated():
    nodes, _ = extract_graph("page-1", SOURCE_ID, RICH_CONTENT + RICH_CONTENT)
    labels = [(n.label, n.entity_type) for n in nodes]
    assert len(labels) == len(set(labels))


def test_empty_content_returns_empty():
    nodes, edges = extract_graph("page-empty", SOURCE_ID, "")
    assert nodes == []
    assert edges == []


def test_content_without_entities_returns_no_edges():
    nodes, edges = extract_graph("page-plain", SOURCE_ID, "The quick brown fox jumps over the lazy dog.")
    assert len(edges) <= len(nodes) * (len(nodes) - 1) // 2


def test_known_entities_present():
    nodes, _ = extract_graph("page-1", SOURCE_ID, RICH_CONTENT)
    labels = {n.label for n in nodes}
    found = labels & {"Apple", "Microsoft", "Google", "San Francisco", "California",
                      "DeepMind", "SpaceX", "Tesla"}
    assert len(found) >= 3, f"Expected known entities, got: {labels}"


def test_node_ids_are_unique():
    nodes, _ = extract_graph("page-1", SOURCE_ID, RICH_CONTENT)
    ids = [n.id for n in nodes]
    assert len(ids) == len(set(ids))


# ── LLM extraction ────────────────────────────────────────────────────────────

def test_llm_extraction_disabled_returns_empty():
    """When ENTITY_LLM_MODEL is blank, extract_graph_llm is a no-op."""
    with patch("knowa.config.settings") as mock_settings:
        mock_settings.entity_llm_model = ""
        mock_settings.openai_api_key = "sk-test"
        nodes, edges = extract_graph_llm("page-1", SOURCE_ID, RICH_CONTENT)
    assert nodes == []
    assert edges == []


def _make_llm_response(entities: list[dict]) -> MagicMock:
    import json
    msg = MagicMock()
    msg.content = json.dumps({"entities": entities})
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def test_llm_extraction_returns_nodes_and_edges():
    entities = [
        {"label": "FastAPI", "type": "FRAMEWORK"},
        {"label": "pgvector", "type": "TECHNOLOGY"},
        {"label": "OpenAI", "type": "ORG"},
    ]
    mock_resp = _make_llm_response(entities)

    with patch("knowa.config.settings") as mock_settings, \
         patch("knowa.indexing.graph_extractor._get_llm_client") as mock_get_client:
        mock_settings.entity_llm_model = "gpt-4o-mini"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_resp
        mock_get_client.return_value = mock_client

        nodes, edges = extract_graph_llm("page-1", SOURCE_ID, "some content")

    assert len(nodes) == 3
    labels = {n.label for n in nodes}
    assert labels == {"FastAPI", "pgvector", "OpenAI"}
    assert all(n.page_id == "page-1" for n in nodes)
    assert all(n.source_id == SOURCE_ID for n in nodes)
    assert all(n.metadata.get("source") == "llm" for n in nodes)
    # 3 entities → 3 pairs
    assert len(edges) == 3


def test_llm_extraction_entity_types_uppercased():
    entities = [{"label": "React", "type": "framework"}]
    mock_resp = _make_llm_response(entities)

    with patch("knowa.config.settings") as mock_settings, \
         patch("knowa.indexing.graph_extractor._get_llm_client") as mock_get_client:
        mock_settings.entity_llm_model = "gpt-4o-mini"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_resp
        mock_get_client.return_value = mock_client

        nodes, _ = extract_graph_llm("page-1", SOURCE_ID, "content")

    assert nodes[0].entity_type == "FRAMEWORK"


def test_llm_extraction_skips_empty_labels():
    entities = [{"label": "", "type": "ORG"}, {"label": "  ", "type": "ORG"}, {"label": "Valid", "type": "ORG"}]
    mock_resp = _make_llm_response(entities)

    with patch("knowa.config.settings") as mock_settings, \
         patch("knowa.indexing.graph_extractor._get_llm_client") as mock_get_client:
        mock_settings.entity_llm_model = "gpt-4o-mini"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_resp
        mock_get_client.return_value = mock_client

        nodes, _ = extract_graph_llm("page-1", SOURCE_ID, "content")

    assert len(nodes) == 1
    assert nodes[0].label == "Valid"


def test_llm_extraction_handles_malformed_json():
    msg = MagicMock()
    msg.content = "this is not json at all"
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]

    with patch("knowa.config.settings") as mock_settings, \
         patch("knowa.indexing.graph_extractor._get_llm_client") as mock_get_client:
        mock_settings.entity_llm_model = "gpt-4o-mini"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = resp
        mock_get_client.return_value = mock_client

        nodes, edges = extract_graph_llm("page-1", SOURCE_ID, "content")

    assert nodes == []
    assert edges == []


def test_llm_extraction_strips_markdown_fences():
    import json
    entities = [{"label": "Kubernetes", "type": "TECHNOLOGY"}]
    msg = MagicMock()
    msg.content = f"```json\n{json.dumps({'entities': entities})}\n```"
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]

    with patch("knowa.config.settings") as mock_settings, \
         patch("knowa.indexing.graph_extractor._get_llm_client") as mock_get_client:
        mock_settings.entity_llm_model = "gpt-4o-mini"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = resp
        mock_get_client.return_value = mock_client

        nodes, _ = extract_graph_llm("page-1", SOURCE_ID, "content")

    assert len(nodes) == 1
    assert nodes[0].label == "Kubernetes"


def test_llm_extraction_handles_api_error():
    with patch("knowa.config.settings") as mock_settings, \
         patch("knowa.indexing.graph_extractor._get_llm_client") as mock_get_client:
        mock_settings.entity_llm_model = "gpt-4o-mini"
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("API down")
        mock_get_client.return_value = mock_client

        nodes, edges = extract_graph_llm("page-1", SOURCE_ID, "content")

    assert nodes == []
    assert edges == []
