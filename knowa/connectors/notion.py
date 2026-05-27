import re
from datetime import datetime, timezone
from typing import Iterator

from notion_client import Client

from .base import WikiPage, WikiSource


def _blocks_to_markdown(blocks: list[dict]) -> str:
    """Convert Notion block objects to markdown text."""
    lines = []
    for block in blocks:
        btype = block.get("type", "")
        data = block.get(btype, {})

        if btype == "paragraph":
            lines.append(_rich_text(data.get("rich_text", [])))
        elif btype in ("heading_1", "heading_2", "heading_3"):
            level = int(btype[-1])
            lines.append(f"{'#' * level} {_rich_text(data.get('rich_text', []))}")
        elif btype == "bulleted_list_item":
            lines.append(f"- {_rich_text(data.get('rich_text', []))}")
        elif btype == "numbered_list_item":
            lines.append(f"1. {_rich_text(data.get('rich_text', []))}")
        elif btype == "toggle":
            lines.append(_rich_text(data.get("rich_text", [])))
        elif btype == "code":
            lang = data.get("language", "")
            code = _rich_text(data.get("rich_text", []))
            lines.append(f"```{lang}\n{code}\n```")
        elif btype == "quote":
            lines.append(f"> {_rich_text(data.get('rich_text', []))}")
        elif btype == "callout":
            lines.append(f"> {_rich_text(data.get('rich_text', []))}")
        elif btype == "divider":
            lines.append("---")
        elif btype == "table_row":
            cells = [_rich_text(c) for c in data.get("cells", [])]
            lines.append("| " + " | ".join(cells) + " |")
        elif btype == "child_database":
            lines.append(f"[Database: {data.get('title', '')}]")
        elif btype == "image":
            caption = _rich_text(data.get("caption", []))
            lines.append(f"![{caption}](image)")
        # Unsupported blocks are silently skipped

    return "\n".join(lines)


def _rich_text(rich_text: list[dict]) -> str:
    return "".join(t.get("plain_text", "") for t in rich_text)


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class NotionConnector(WikiSource):
    def __init__(self, api_key: str, workspace_id: str = "default"):
        self._client = Client(auth=api_key)
        self._workspace_id = workspace_id

    @property
    def source_type(self) -> str:
        return "notion"

    @property
    def source_id(self) -> str:
        return self._workspace_id

    def fetch_all_pages(self) -> Iterator[WikiPage]:
        yield from self._search_pages(filter_edited_after=None)

    def fetch_page(self, page_id: str) -> WikiPage:
        page_meta = self._client.pages.retrieve(page_id)
        return self._build_wiki_page(page_meta)

    def fetch_page_recursive(self, page_id: str) -> Iterator[WikiPage]:
        """Yield this page and all descendant sub-pages depth-first."""
        page_meta = self._client.pages.retrieve(page_id)
        blocks = self._fetch_blocks(page_id)
        yield self._build_wiki_page_from_blocks(page_meta, blocks)
        for block in blocks:
            if block.get("type") == "child_page":
                yield from self.fetch_page_recursive(block["id"])

    def get_changed_since(self, since: datetime) -> Iterator[WikiPage]:
        yield from self._search_pages(filter_edited_after=since)

    def get_deleted_since(self, since: datetime) -> Iterator[str]:
        # Notion API does not expose deleted pages; return empty.
        # Implement tombstone tracking externally if needed.
        return iter([])

    # ------------------------------------------------------------------
    def _search_pages(self, filter_edited_after: datetime | None) -> Iterator[WikiPage]:
        params: dict = {
            "filter": {"property": "object", "value": "page"},
            "page_size": 100,
        }
        if filter_edited_after:
            params["filter"] = {
                "and": [
                    {"property": "object", "value": "page"},
                    {"timestamp": "last_edited_time", "last_edited_time": {
                        "after": filter_edited_after.isoformat()
                    }},
                ]
            }

        cursor = None
        while True:
            if cursor:
                params["start_cursor"] = cursor
            response = self._client.search(**params)
            for result in response.get("results", []):
                try:
                    yield self._build_wiki_page(result)
                except Exception:
                    continue  # Skip unparseable pages
            if not response.get("has_more"):
                break
            cursor = response.get("next_cursor")

    def _build_wiki_page(self, page_meta: dict) -> WikiPage:
        page_id = page_meta["id"]
        title = self._extract_title(page_meta)
        url = page_meta.get("url")
        last_edited = _parse_dt(page_meta.get("last_edited_time"))

        content = self._fetch_page_content(page_id)

        return WikiPage(
            id=page_id,
            title=title,
            content=content,
            url=url,
            last_edited_at=last_edited,
            source_type=self.source_type,
            source_id=self.source_id,
            metadata={"notion_id": page_id},
        )

    def _fetch_blocks(self, page_id: str) -> list[dict]:
        all_blocks = []
        cursor = None
        while True:
            params = {"block_id": page_id, "page_size": 100}
            if cursor:
                params["start_cursor"] = cursor
            response = self._client.blocks.children.list(**params)
            all_blocks.extend(response.get("results", []))
            if not response.get("has_more"):
                break
            cursor = response.get("next_cursor")
        return all_blocks

    def _fetch_page_content(self, page_id: str) -> str:
        return _blocks_to_markdown(self._fetch_blocks(page_id))

    def _build_wiki_page_from_blocks(self, page_meta: dict, blocks: list[dict]) -> WikiPage:
        """Build WikiPage from already-fetched blocks (avoids double API call)."""
        page_id = page_meta["id"]
        return WikiPage(
            id=page_id,
            title=self._extract_title(page_meta),
            content=_blocks_to_markdown(blocks),
            url=page_meta.get("url"),
            last_edited_at=_parse_dt(page_meta.get("last_edited_time")),
            source_type=self.source_type,
            source_id=self.source_id,
            metadata={"notion_id": page_id},
        )

    @staticmethod
    def _extract_title(page_meta: dict) -> str:
        props = page_meta.get("properties", {})
        for prop in props.values():
            if prop.get("type") == "title":
                texts = prop.get("title", [])
                return "".join(t.get("plain_text", "") for t in texts).strip()
        return page_meta.get("id", "Untitled")
