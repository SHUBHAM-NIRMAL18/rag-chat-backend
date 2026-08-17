import io
import hashlib
from typing import Tuple
from pypdf import PdfReader
from fastapi import UploadFile, HTTPException


class DocumentParserService:
    ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".json"}
    MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB max

    @staticmethod
    def _extract_pdf_text(content: bytes) -> str:
        pdf_file = io.BytesIO(content)
        reader = PdfReader(pdf_file)
        extracted_text: list[str] = []

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                extracted_text.append(page_text)

        return "\n\n".join(extracted_text).strip()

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
    async def extract_text_from_file(cls, file: UploadFile) -> Tuple[str, str, int, str]:
        filename = file.filename or "unknown"
        ext = "." + filename.split(".")[-1].lower() if "." in filename else ""

        if ext not in cls.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{ext}'. Allowed formats: {list(cls.ALLOWED_EXTENSIONS)}",
            )

        content = await file.read()
        file_size = len(content)

        if file_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        if file_size > cls.MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"File size exceeds maximum allowed limit of {cls.MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB.",
            )

        content_hash = hashlib.sha256(content).hexdigest()

        if ext == ".pdf":
            text = cls._extract_pdf_text(content)
        else:
            text = cls._extract_txt_text(content)

        if not text:
            raise HTTPException(status_code=400, detail="Could not extract any readable text from the file.")

        return text, ext, file_size, content_hash


document_parser = DocumentParserService()
