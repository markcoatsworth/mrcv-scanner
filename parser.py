import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}


def parse_resume(file_path: Path) -> Optional[str]:
    ext = file_path.suffix.lower()
    try:
        if ext == ".pdf":
            return _parse_pdf(file_path)
        elif ext in (".docx", ".doc"):
            return _parse_docx(file_path)
        elif ext == ".txt":
            return file_path.read_text(encoding="utf-8", errors="replace")
        else:
            return None
    except Exception as e:
        logger.warning(f"Failed to parse {file_path.name}: {e}")
        return None


def _parse_pdf(file_path: Path) -> str:
    from pdfminer.high_level import extract_text
    text = extract_text(str(file_path))
    return text or ""


def _parse_docx(file_path: Path) -> str:
    from docx import Document
    doc = Document(str(file_path))
    return "\n".join(p.text for p in doc.paragraphs)


def load_resumes(folder: Path) -> dict[str, str]:
    resumes: dict[str, str] = {}
    for file_path in sorted(folder.iterdir()):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = parse_resume(file_path)
        if text and text.strip():
            resumes[file_path.name] = text
        else:
            logger.warning(f"Skipping {file_path.name}: no text extracted")
    return resumes
