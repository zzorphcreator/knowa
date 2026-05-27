import base64
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .base import WikiPage, WikiSource

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx", ".json", ".csv"}
_OCR_CHAR_THRESHOLD = 50  # chars per page below which pypdf result is considered empty
_ocr_client = None


def _get_ocr_client():
    global _ocr_client
    if _ocr_client is None:
        from openai import OpenAI
        from knowa.config import settings
        _ocr_client = OpenAI(api_key=settings.openai_api_key)
    return _ocr_client


class LocalDirectoryConnector(WikiSource):
    def __init__(self, directory: str):
        self._dir = Path(directory).resolve()
        if not self._dir.is_dir():
            raise ValueError(f"Not a directory: {directory}")

    @property
    def source_type(self) -> str:
        return "local"

    @property
    def source_id(self) -> str:
        return str(self._dir)

    def fetch_all_pages(self) -> Iterator[WikiPage]:
        for path in self._iter_files():
            try:
                yield self._build_page(path)
            except Exception as exc:
                logger.warning("Skipping %s: %s", path, exc)

    def fetch_page(self, page_id: str) -> WikiPage:
        return self._build_page(Path(page_id))

    def get_changed_since(self, since: datetime) -> Iterator[WikiPage]:
        for path in self._iter_files():
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            if mtime > since:
                try:
                    yield self._build_page(path)
                except Exception as exc:
                    logger.warning("Skipping %s: %s", path, exc)

    def get_deleted_since(self, since: datetime) -> Iterator[str]:
        from knowa.storage.page_store import get_page_ids_by_source
        on_disk = {str(p) for p in self._iter_files()}
        for page_id in get_page_ids_by_source(self.source_id):
            if page_id not in on_disk:
                yield page_id

    def iter_page_specs(self, since: datetime | None = None) -> Iterator[Path]:
        """Yield file paths without reading content — allows workers to build in parallel."""
        for path in self._iter_files():
            if since is not None:
                mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
                if mtime <= since:
                    continue
            yield path

    def build_page(self, spec: Path) -> WikiPage:
        return self._build_page(spec)

    def _iter_files(self) -> Iterator[Path]:
        for path in sorted(self._dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                yield path

    def _build_page(self, path: Path) -> WikiPage:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        title = path.stem.replace("-", " ").replace("_", " ").title()
        content = _extract_text(path)
        return WikiPage(
            id=str(path),
            title=title,
            content=content,
            url=path.as_uri(),
            last_edited_at=mtime,
            source_type=self.source_type,
            source_id=self.source_id,
            metadata={"file_path": str(path), "file_type": path.suffix.lower()},
        )


def _extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt"):
        text = path.read_text(errors="replace")
    elif suffix == ".json":
        text = _extract_json(path)
    elif suffix == ".pdf":
        text = _extract_pdf(path)
    elif suffix == ".docx":
        text = _extract_docx(path)
    elif suffix == ".csv":
        text = _extract_csv(path)
    else:
        return ""
    return text.replace("\x00", "")


def _extract_json(path: Path) -> str:
    import json
    text = path.read_text(errors="replace")
    try:
        data = json.loads(text)
        return json.dumps(data, indent=2, ensure_ascii=False)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON in %s: %s — indexing as plain text", path, exc)
        return text


def _extract_pdf(path: Path) -> str:
    import pypdf
    from knowa.config import settings

    reader = pypdf.PdfReader(str(path))
    pages_text = []
    for i, page in enumerate(reader.pages):
        pypdf_text = (page.extract_text() or "").strip()

        if settings.local_docs_vision_ocr:
            # Use vision for every page — pypdf misreads complex layouts (tables,
            # columns, multi-section utility bills) even when it extracts some text.
            # Fall back to pypdf only if vision fails.
            ocr_text = _ocr_pdf_page_with_vision(path, i)
            text = ocr_text if ocr_text else pypdf_text
        else:
            # Vision disabled: use pypdf, with a last-resort vision attempt for
            # pages that are essentially blank (scanned images with no text layer).
            if len(pypdf_text) < _OCR_CHAR_THRESHOLD:
                ocr_text = _ocr_pdf_page_with_vision(path, i)
                text = ocr_text if ocr_text else pypdf_text
            else:
                text = pypdf_text

        pages_text.append(text)
    return "\n\n".join(pages_text)


def _ocr_pdf_page_with_vision(path: Path, page_index: int) -> str:
    try:
        import fitz  # pymupdf
    except ImportError:
        logger.warning("pymupdf not installed — cannot OCR %s page %d", path, page_index)
        return ""

    from knowa.config import settings

    doc = fitz.open(str(path))
    page = doc[page_index]
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img_b64 = base64.b64encode(pix.tobytes("png")).decode()

    client = _get_ocr_client()
    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Extract all text from this document page. "
                            "Return only the extracted text, preserving structure with newlines."
                        ),
                    },
                ],
            }],
            max_completion_tokens=4096,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:
        logger.warning("Vision OCR failed for %s page %d: %s", path, page_index, exc)
        return ""


def _extract_docx(path: Path) -> str:
    import docx
    doc = docx.Document(str(path))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_csv(path: Path) -> str:
    import csv
    rows = list(csv.reader(path.read_text(errors="replace").splitlines()))
    if not rows:
        return ""
    headers = rows[0]
    if len(rows) == 1:
        return " | ".join(headers)
    blocks = []
    for row in rows[1:]:
        pairs = [
            f"{headers[i] if i < len(headers) else f'Column_{i+1}'}: {val}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        if pairs:
            blocks.append("\n".join(pairs))
    return "\n\n".join(blocks)
