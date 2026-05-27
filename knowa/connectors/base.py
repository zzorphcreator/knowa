from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator


@dataclass
class WikiPage:
    id: str
    title: str
    content: str              # Markdown text
    url: str | None
    last_edited_at: datetime | None
    source_type: str          # "notion", "confluence", etc.
    source_id: str            # workspace/space identifier
    metadata: dict = field(default_factory=dict)


class WikiSource(ABC):
    """Abstract base for all wiki connectors."""

    @property
    @abstractmethod
    def source_type(self) -> str:
        """Unique identifier for this connector type, e.g. 'notion'."""

    @property
    @abstractmethod
    def source_id(self) -> str:
        """Unique identifier for this specific workspace/space instance."""

    @abstractmethod
    def fetch_all_pages(self) -> Iterator[WikiPage]:
        """Yield all pages in the source."""

    @abstractmethod
    def fetch_page(self, page_id: str) -> WikiPage:
        """Fetch a single page by ID."""

    def fetch_page_recursive(self, page_id: str) -> Iterator[WikiPage]:
        """Yield a page and all its descendants. Default: single page only."""
        yield self.fetch_page(page_id)

    @abstractmethod
    def get_changed_since(self, since: datetime) -> Iterator[WikiPage]:
        """Yield only pages modified after `since`."""

    @abstractmethod
    def get_deleted_since(self, since: datetime) -> Iterator[str]:
        """Yield IDs of pages deleted after `since`."""

    def iter_page_specs(self, since: datetime | None = None) -> Iterator | None:
        """Return an iterator of lightweight specs (e.g. file paths) for parallel building.

        Return None if the connector does not support split enumeration/building.
        When not None, build_page() must also be implemented.
        """
        return None

    def build_page(self, spec) -> "WikiPage":
        """Build a WikiPage from a spec returned by iter_page_specs."""
        raise NotImplementedError
