import json
import logging
import re
import uuid
from dataclasses import dataclass

import spacy

_nlp: spacy.Language | None = None
_nlp_checked: bool = False
_llm_client = None

logger = logging.getLogger(__name__)

_COOCCURRENCE_RELATION = "related_to"

# Instruct LLM to focus on entities spaCy misses and use OntoNotes labels for overlap.
_LLM_PROMPT = (
    "Extract named entities from the text below. Focus on entities standard NLP tools miss: "
    "products, technologies, frameworks, features, and domain-specific concepts.\n\n"
    "For entities overlapping with standard NLP use: PERSON, ORG, GPE, LOC.\n"
    "For domain-specific entities use descriptive types: PRODUCT, TECHNOLOGY, CONCEPT, FRAMEWORK, FEATURE.\n\n"
    "Return JSON only — no prose: {\"entities\": [{\"label\": \"...\", \"type\": \"...\"}]}\n"
    "Limit to 30 most important entities. Use canonical labels (e.g. \"React\" not \"the React library\").\n\n"
    "Text:\n"
)

# ~2000 tokens — balances entity coverage against per-page LLM cost
_LLM_CONTENT_LIMIT = 8_000


@dataclass
class GraphNode:
    id: str
    page_id: str
    source_id: str
    label: str
    entity_type: str
    metadata: dict


@dataclass
class GraphEdge:
    id: str
    source_id: str
    target_id: str
    relation: str
    page_id: str
    metadata: dict


def _get_nlp() -> spacy.Language | None:
    global _nlp, _nlp_checked
    if not _nlp_checked:
        _nlp_checked = True
        from knowa.config import settings
        model = settings.spacy_model
        try:
            _nlp = spacy.load(model)
        except OSError:
            logger.warning(
                "spaCy model '%s' not found — graph extraction disabled. "
                "Run: python -m spacy download %s",
                model, model,
            )
    return _nlp


def is_spacy_available() -> bool:
    return _get_nlp() is not None


def _get_llm_client():
    global _llm_client
    if _llm_client is None:
        from openai import OpenAI
        from knowa.config import settings
        _llm_client = OpenAI(
            api_key=settings.entity_llm_api_key or settings.openai_api_key,
            base_url=settings.entity_llm_base_url or None,
            timeout=30,
        )
    return _llm_client


def extract_graph(page_id: str, source_id: str, content: str) -> tuple[list[GraphNode], list[GraphEdge]]:
    """Extract named entities as nodes and co-occurrence pairs as edges via spaCy NER."""
    nlp = _get_nlp()
    if nlp is None:
        return [], []
    doc = nlp(content[:100_000])  # spaCy cap to avoid memory issues on huge pages

    seen: dict[tuple[str, str], GraphNode] = {}
    for ent in doc.ents:
        key = (ent.text.strip(), ent.label_)
        if key not in seen:
            seen[key] = GraphNode(
                id=str(uuid.uuid4()),
                page_id=page_id,
                source_id=source_id,
                label=ent.text.strip(),
                entity_type=ent.label_,
                metadata={},
            )

    nodes = list(seen.values())

    edges: list[GraphEdge] = []
    entity_by_label: dict[str, GraphNode] = {n.label: n for n in nodes}

    for sent in doc.sents:
        sent_entities = [
            entity_by_label[e.text.strip()]
            for e in sent.ents
            if e.text.strip() in entity_by_label
        ]
        seen_pairs: set[tuple[str, str]] = set()
        for i, a in enumerate(sent_entities):
            for b in sent_entities[i + 1:]:
                pair = tuple(sorted([a.id, b.id]))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                edges.append(GraphEdge(
                    id=str(uuid.uuid4()),
                    source_id=a.id,
                    target_id=b.id,
                    relation=_COOCCURRENCE_RELATION,
                    page_id=page_id,
                    metadata={},
                ))

    return nodes, edges


def extract_graph_llm(page_id: str, source_id: str, content: str) -> tuple[list[GraphNode], list[GraphEdge]]:
    """Extract entities via LLM. Additive to spaCy — call after extract_graph().

    Uses document-level co-occurrence edges (sentence boundaries unavailable from LLM output).
    Content is truncated to _LLM_CONTENT_LIMIT chars for cost control.
    Returns empty lists when ENTITY_LLM_MODEL is not configured.
    """
    from knowa.config import settings
    if not settings.entity_llm_model:
        return [], []

    client = _get_llm_client()
    try:
        response = client.chat.completions.create(
            model=settings.entity_llm_model,
            messages=[{"role": "user", "content": _LLM_PROMPT + content[:_LLM_CONTENT_LIMIT]}],
            temperature=0,
        )
        raw = (response.choices[0].message.content or "").strip()
        # Strip markdown code fences some providers wrap around JSON
        raw = re.sub(r"^```\w*\n?", "", raw)
        raw = re.sub(r"\n?```\s*$", "", raw)
        data = json.loads(raw)
    except Exception as exc:
        logger.warning("LLM entity extraction failed for page %s: %s", page_id, exc)
        return [], []

    nodes: list[GraphNode] = []
    for ent in data.get("entities", []):
        label = str(ent.get("label", "")).strip()
        etype = str(ent.get("type", "CONCEPT")).strip().upper()
        if not label:
            continue
        nodes.append(GraphNode(
            id=str(uuid.uuid4()),
            page_id=page_id,
            source_id=source_id,
            label=label,
            entity_type=etype,
            metadata={"source": "llm"},
        ))

    # Document-level co-occurrence: all LLM-extracted entities on the same page are connected
    edges: list[GraphEdge] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            pair = tuple(sorted([a.id, b.id]))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                edges.append(GraphEdge(
                    id=str(uuid.uuid4()),
                    source_id=a.id,
                    target_id=b.id,
                    relation=_COOCCURRENCE_RELATION,
                    page_id=page_id,
                    metadata={},
                ))

    return nodes, edges
