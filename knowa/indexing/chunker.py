import uuid
from dataclasses import dataclass

import tiktoken

from knowa.config import settings


@dataclass
class Chunk:
    id: str
    page_id: str
    parent_id: str | None
    chunk_type: str   # "parent" or "child"
    content: str
    token_count: int
    chunk_index: int
    metadata: dict


def _tokenize(text: str, enc: tiktoken.Encoding) -> list[int]:
    return enc.encode(text)


def _decode(tokens: list[int], enc: tiktoken.Encoding) -> str:
    return enc.decode(tokens)


def chunk_page(page_id: str, content: str) -> list[Chunk]:
    """
    Split content into hierarchical parent/child chunks.
    Returns parent chunks (2048 tok) each with child chunks (512 tok).
    """
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = _tokenize(content, enc)

    parent_size = settings.parent_chunk_size
    child_size = settings.child_chunk_size
    overlap = settings.chunk_overlap

    chunks: list[Chunk] = []

    # Slide a parent window across the full token list
    parent_index = 0
    p_start = 0
    while p_start < len(tokens):
        p_end = min(p_start + parent_size, len(tokens))
        parent_tokens = tokens[p_start:p_end]
        parent_text = _decode(parent_tokens, enc)
        parent_id = str(uuid.uuid4())

        chunks.append(Chunk(
            id=parent_id,
            page_id=page_id,
            parent_id=None,
            chunk_type="parent",
            content=parent_text,
            token_count=len(parent_tokens),
            chunk_index=parent_index,
            metadata={},
        ))

        # Slide child windows within this parent
        child_index = 0
        c_start = p_start
        while c_start < p_end:
            c_end = min(c_start + child_size, p_end)
            child_tokens = tokens[c_start:c_end]
            child_text = _decode(child_tokens, enc)

            chunks.append(Chunk(
                id=str(uuid.uuid4()),
                page_id=page_id,
                parent_id=parent_id,
                chunk_type="child",
                content=child_text,
                token_count=len(child_tokens),
                chunk_index=child_index,
                metadata={},
            ))

            child_index += 1
            c_start += child_size - overlap

        parent_index += 1
        p_start += parent_size - overlap

    return chunks
