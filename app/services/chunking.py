from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List
from enum import Enum


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    SEMANTIC = "semantic"


@dataclass
class TextChunk:
    index: int
    text: str
    char_count: int


class BaseChunker(ABC):
    @abstractmethod
    def chunk(self, text: str) -> List[TextChunk]:
        pass


class FixedSizeChunker(BaseChunker):
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str) -> List[TextChunk]:
        cleaned_text = text.strip()
        if not cleaned_text:
            return []

        chunks: List[TextChunk] = []
        start = 0
        text_len = len(cleaned_text)
        index = 0
        step = self.chunk_size - self.chunk_overlap

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk_content = cleaned_text[start:end].strip()
            if chunk_content:
                chunks.append(
                    TextChunk(
                        index=index,
                        text=chunk_content,
                        char_count=len(chunk_content),
                    )
                )
                index += 1
            if end == text_len:
                break
            start += step

        return chunks
