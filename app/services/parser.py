import io
import os
import re
import json
import hashlib
from typing import Tuple
from pypdf import PdfReader
from fastapi import UploadFile, HTTPException


class DocumentParserService:
    ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".json"}
    MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB max
    CHUNK_READ_SIZE = 64 * 1024  # 64 KB chunk size for streaming read

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Sanitize uploaded filename to prevent directory traversal and injection."""
        if not filename or not filename.strip():
            return "unnamed_document"
        if "\x00" in filename:
            raise HTTPException(status_code=400, detail="Filename contains invalid null characters.")
        # Strip directory components
        clean_name = os.path.basename(filename.replace("\\", "/"))
        # Remove dangerous traversal patterns
        clean_name = re.sub(r"\.\.+", ".", clean_name).strip()
        if not clean_name or clean_name.startswith("."):
            clean_name = "document" + (os.path.splitext(filename)[1] or "")
        return clean_name[:255]

    @staticmethod
    def _extract_pdf_text(content: bytes) -> str:
        try:
            pdf_file = io.BytesIO(content)
            reader = PdfReader(pdf_file)
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception:
                    raise HTTPException(status_code=400, detail="Encrypted/password-protected PDFs are not supported.")
            extracted_text: list[str] = []

            for page_idx, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_text.append(page_text)
                except Exception:
                    continue

            return "\n\n".join(extracted_text).strip()
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read or parse PDF content: {str(e)}")

    @staticmethod
    def _extract_txt_text(content: bytes) -> str:
        try:
            return content.decode("utf-8").strip()
        except UnicodeDecodeError:
            try:
                return content.decode("latin-1").strip()
            except Exception:
                return content.decode("utf-8", errors="ignore").strip()

    @classmethod
    def _extract_json_text(cls, content: bytes) -> str:
        raw_text = cls._extract_txt_text(content)
        try:
            parsed = json.loads(raw_text)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid JSON file format: {e.msg} at line {e.lineno} column {e.colno}.",
            )

    @classmethod
    async def extract_text_from_file(cls, file: UploadFile) -> Tuple[str, str, int, str]:
        raw_filename = file.filename or "unknown"
        safe_filename = cls.sanitize_filename(raw_filename)
        ext = "." + safe_filename.split(".")[-1].lower() if "." in safe_filename else ""

        if ext not in cls.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{ext}'. Allowed formats: {sorted(list(cls.ALLOWED_EXTENSIONS))}",
            )

        # Safe bounded streaming read to prevent OOM
        content_chunks = []
        total_size = 0
        hasher = hashlib.sha256()

        while True:
            chunk = await file.read(cls.CHUNK_READ_SIZE)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > cls.MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail=f"File size exceeds maximum allowed limit of {cls.MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB.",
                )
            content_chunks.append(chunk)
            hasher.update(chunk)

        if total_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        content = b"".join(content_chunks)
        content_hash = hasher.hexdigest()

        if ext == ".pdf":
            text = cls._extract_pdf_text(content)
        elif ext == ".json":
            text = cls._extract_json_text(content)
        else:
            text = cls._extract_txt_text(content)

        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract any readable text from the file.")

        return text.strip(), ext, total_size, content_hash


document_parser = DocumentParserService()
