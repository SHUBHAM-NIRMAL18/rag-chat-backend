from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List
from enum import Enum
import re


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


class SemanticStructuralChunker(BaseChunker):
    def __init__(self, max_chunk_size: int = 600, min_chunk_size: int = 100):
        if max_chunk_size < 50:
            raise ValueError("max_chunk_size must be at least 50")
        if min_chunk_size < 0:
            raise ValueError("min_chunk_size must be >= 0")
        if min_chunk_size >= max_chunk_size:
            raise ValueError("min_chunk_size must be strictly less than max_chunk_size")
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.sentence_regex = re.compile(r"(?<=[.!?])\s+|\n{2,}")

    def chunk(self, text: str) -> List[TextChunk]:
        cleaned_text = text.strip()
        if not cleaned_text:
            return []

        raw_segments = self.sentence_regex.split(cleaned_text)
        sentences = [s.strip() for s in raw_segments if s.strip()]

        if not sentences:
            return []

        chunks: List[TextChunk] = []
        current_chunk: List[str] = []
        current_length = 0
        index = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if sentence_len > self.max_chunk_size:
                if current_chunk:
                    chunk_text = " ".join(current_chunk).strip()
                    chunks.append(TextChunk(index=index, text=chunk_text, char_count=len(chunk_text)))
                    index += 1
                    current_chunk = []
                    current_length = 0

                words = sentence.split()
                sub_chunk: List[str] = []
                sub_len = 0
                for word in words:
                    if sub_len + len(word) + 1 > self.max_chunk_size and sub_chunk:
                        sub_text = " ".join(sub_chunk).strip()
                        chunks.append(TextChunk(index=index, text=sub_text, char_count=len(sub_text)))
                        index += 1
                        sub_chunk = []
                        sub_len = 0
                    sub_chunk.append(word)
                    sub_len += len(word) + 1
                if sub_chunk:
                    sub_text = " ".join(sub_chunk).strip()
                    chunks.append(TextChunk(index=index, text=sub_text, char_count=len(sub_text)))
                    index += 1
                continue

            if current_length + sentence_len + 1 > self.max_chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk).strip()
                chunks.append(TextChunk(index=index, text=chunk_text, char_count=len(chunk_text)))
                index += 1
                current_chunk = [sentence]
                current_length = sentence_len
            else:
                current_chunk.append(sentence)
                current_length += sentence_len + 1

        if current_chunk:
            chunk_text = " ".join(current_chunk).strip()
            chunks.append(TextChunk(index=index, text=chunk_text, char_count=len(chunk_text)))

        return chunks


def get_chunker(strategy: ChunkStrategy, chunk_size: int = 500, chunk_overlap: int = 50) -> BaseChunker:
    if strategy == ChunkStrategy.FIXED:
        return FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif strategy == ChunkStrategy.SEMANTIC:
        return SemanticStructuralChunker(max_chunk_size=chunk_size)
    raise ValueError(f"Unknown chunk strategy: {strategy}")
