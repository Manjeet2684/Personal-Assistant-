"""Upload validation and text sanitisation.

This is a single-user localhost tool, so there is no authentication. The controls
here exist to stop the app from harming itself: path traversal on stored files,
unbounded uploads, and hostile characters inside indexed text.
"""

import mimetypes
import re
import unicodedata
from pathlib import Path

from app.config import SUPPORTED_EXTENSIONS

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ \-()\[\]]+")

# Directional overrides can make indexed text render differently than it reads.
_BIDI_CONTROLS = dict.fromkeys(
    [0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069, 0x200F, 0x200E]
)

# A conservative allowlist: value is the set of MIME types we accept for that
# extension. Browsers are inconsistent, so an empty/unknown type is tolerated.
_ALLOWED_MIME_PREFIXES: dict[str, tuple[str, ...]] = {
    ".pdf": ("application/pdf", "application/octet-stream"),
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    ),
}


class UploadRejected(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def safe_filename(raw: str) -> str:
    """Reduce an arbitrary client-supplied name to a bare, safe file name."""
    name = unicodedata.normalize("NFKC", raw or "").strip()
    name = name.replace("\\", "/")
    name = name.split("/")[-1]
    name = "".join(ch for ch in name if ch.isprintable())
    name = _UNSAFE_CHARS.sub("_", name).strip(" .")
    if not name or name in {".", ".."}:
        name = "upload"
    return name[:120]


def validate_upload(filename: str, size_bytes: int, max_bytes: int, content_type: str | None) -> str:
    """Validate an upload and return the sanitised file name."""
    name = safe_filename(filename)
    ext = Path(name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise UploadRejected(f"Unsupported file type '{ext or name}'.", 400)
    if size_bytes <= 0:
        raise UploadRejected("File is empty.", 400)
    if size_bytes > max_bytes:
        raise UploadRejected(
            f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.", 413
        )

    allowed = _ALLOWED_MIME_PREFIXES.get(ext)
    if allowed and content_type:
        declared = content_type.split(";")[0].strip().lower()
        if declared and declared not in allowed:
            raise UploadRejected(
                f"Declared content type '{declared}' does not match '{ext}'.", 400
            )
    return name


def guess_mime(filename: str) -> str:
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def sanitize_text(text: str) -> str:
    """Strip control characters that could disguise indexed content."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    return text.translate(_BIDI_CONTROLS)


def document_dir(files_dir: Path, document_id: str) -> Path:
    """Storage path for a document. The id is app-generated, never user input."""
    if not re.fullmatch(r"[0-9a-f]{32}", document_id):
        raise ValueError("invalid document id")
    return files_dir / document_id
