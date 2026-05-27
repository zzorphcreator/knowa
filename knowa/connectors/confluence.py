import re
from datetime import datetime
from typing import Iterator

import requests
from markdownify import markdownify as _md
from requests.auth import HTTPBasicAuth

from .base import WikiPage, WikiSource


def _storage_to_markdown(html: str) -> str:
    """Convert Confluence storage format (XHTML) to markdown."""

    def _replace_code_macro(m: re.Match) -> str:
        inner = m.group(1)
        lang_m = re.search(
            r'<ac:parameter[^>]*ac:name="language"[^>]*>(.*?)</ac:parameter>',
            inner, re.DOTALL,
        )
        lang = lang_m.group(1).strip() if lang_m else ""
        body_m = re.search(r'<ac:plain-text-body>(.*?)</ac:plain-text-body>', inner, re.DOTALL)
        body = body_m.group(1) if body_m else ""
        body = re.sub(r'<!\[CDATA\[(.*?)]]>', r'\1', body, flags=re.DOTALL)
        return f'<pre><code class="{lang}">{body}</code></pre>'

    processed = re.sub(
        r'<ac:structured-macro[^>]*ac:name="code"[^>]*>(.*?)</ac:structured-macro>',
        _replace_code_macro,
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return _md(processed, heading_style="ATX", bullets="-", strip=["img", "ac:image"]).strip()


class ConfluenceConnector(WikiSource):
    """Confluence Cloud connector (*.atlassian.net)."""

    def __init__(self, base_url: str, username: str, api_token: str, space_key: str):
        self._base_url = base_url.rstrip("/")
        self._space_key = space_key.upper()
        self._auth = HTTPBasicAuth(username, api_token)
        self._api = f"{self._base_url}/wiki/rest/api"

    @property
    def source_type(self) -> str:
        return "confluence"

    @property
    def source_id(self) -> str:
        domain = self._base_url.replace("https://", "").replace("http://", "").split("/")[0]
        return f"{domain}/{self._space_key}"

    def fetch_all_pages(self) -> Iterator[WikiPage]:
        yield from self._paginate(
            f"{self._api}/content",
            {"spaceKey": self._space_key, "type": "page", "expand": "body.storage,version"},
        )

    def fetch_page(self, page_id: str) -> WikiPage:
        data = self._get(
            f"{self._api}/content/{page_id}",
            {"expand": "body.storage,version"},
        )
        return self._build_page(data)

    def get_changed_since(self, since: datetime) -> Iterator[WikiPage]:
        since_str = since.strftime("%Y-%m-%d %H:%M")
        cql = f'type=page AND space="{self._space_key}" AND lastModified>"{since_str}"'
        yield from self._paginate(
            f"{self._api}/content/search",
            {"cql": cql, "expand": "body.storage,version"},
        )

    def get_deleted_since(self, since: datetime) -> Iterator[str]:
        # Confluence API does not expose deleted pages; return empty.
        return iter([])

    # ------------------------------------------------------------------

    def _paginate(self, url: str, params: dict) -> Iterator[WikiPage]:
        start = 0
        limit = 50
        while True:
            data = self._get(url, {**params, "limit": limit, "start": start})
            results = data.get("results", [])
            for item in results:
                try:
                    yield self._build_page(item)
                except Exception:
                    continue
            if len(results) < limit:
                break
            start += len(results)

    def _build_page(self, data: dict) -> WikiPage:
        page_id = str(data["id"])
        title = data.get("title", "Untitled")
        body_html = data.get("body", {}).get("storage", {}).get("value", "")
        content = _storage_to_markdown(body_html)
        return WikiPage(
            id=page_id,
            title=title,
            content=content,
            url=self._page_url(data),
            last_edited_at=self._parse_date(data),
            source_type=self.source_type,
            source_id=self.source_id,
            metadata={"confluence_id": page_id, "space_key": self._space_key},
        )

    def _page_url(self, data: dict) -> str | None:
        links = data.get("_links", {})
        base = links.get("base", "")
        webui = links.get("webui", "")
        return f"{base}{webui}" if webui else None

    def _parse_date(self, data: dict) -> datetime | None:
        try:
            when = data["version"]["when"]
            return datetime.fromisoformat(when.replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            return None

    def _get(self, url: str, params: dict | None = None) -> dict:
        resp = requests.get(
            url,
            params=params,
            auth=self._auth,
            headers={"Accept": "application/json"},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
