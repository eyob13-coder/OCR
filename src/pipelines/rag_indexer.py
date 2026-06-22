#RAG indexing pipeline for Ethiopian Orthodox manuscript texts

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any

from api.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    text: str
    language: str


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    embedding: list[float]


@dataclass
class UpsertResult:
    inserted_rows: int


class RAGIndexer:
    """Pipeline for chunking, embedding, and storing OCR text."""

    # Ge'ez sentence boundaries: Full stop (።), Semicolon (፤)
    # We split on ። and ፤ for hard boundaries.
    _GEEZ_PUNCTUATION_PATTERN = re.compile(r"([።፤])")

    def __init__(self) -> None:
        self.openai_key = settings.OPENAI_API_KEY
        self.db_url = settings.PGVECTOR_URL or settings.DATABASE_URL
        self._openai_client = None

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            try:
                # pyrefly: ignore [missing-import]
                from openai import AsyncOpenAI

                if not self.openai_key:
                    logger.warning("OPENAI_API_KEY is not set. Embeddings may fail.")
                self._openai_client = AsyncOpenAI(api_key=self.openai_key)
            except ImportError:
                logger.error("openai package not installed. Run `pip install eotc-ocr[rag]`")
                raise
        return self._openai_client

    def chunk_text(self, text: str, language: str) -> list[Chunk]:
        """Split text by sentence boundary aware of Ge'ez punctuation."""
        if not text.strip():
            return []

        # Split using regex but keep the punctuation attached to the preceding text
        # re.split with capture group keeps the delimiters in the result list
        parts = self._GEEZ_PUNCTUATION_PATTERN.split(text)
        
        sentences = []
        
        for i in range(0, len(parts), 2):
            part = parts[i].strip()
            punct = parts[i+1] if i + 1 < len(parts) else ""
            if part or punct:
                sentences.append((part + punct).strip())

        # Group sentences into chunks of approx 200-400 tokens
        # For simplicity without a tokenizer, we use ~30 words as an approximation of 100 tokens,
        # so ~90 words for 300 tokens. Ge'ez tokens are roughly 1:1 with words.
        TARGET_WORDS = 90
        
        chunks = []
        current_chunk_words = 0
        current_chunk_sentences = []
        
        for sentence in sentences:
            if not sentence:
                continue
                
            word_count = len(sentence.split())
            if current_chunk_words + word_count > TARGET_WORDS and current_chunk_sentences:
                chunks.append(Chunk(
                    text=" ".join(current_chunk_sentences),
                    language=language
                ))
                current_chunk_sentences = [sentence]
                current_chunk_words = word_count
            else:
                current_chunk_sentences.append(sentence)
                current_chunk_words += word_count
                
        if current_chunk_sentences:
            chunks.append(Chunk(
                text=" ".join(current_chunk_sentences),
                language=language
            ))
            
        return chunks

    async def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        #Embed text chunks using OpenAI.
        if not chunks:
            return []

        client = self._get_openai_client()
        texts = [c.text for c in chunks]

        # Use text-embedding-3-small
        try:
            response = await client.embeddings.create(
                input=texts,
                model="text-embedding-3-small"
            )
        except Exception as e:
            logger.error("Failed to generate embeddings: %s", e)
            raise

        embedded_chunks = []
        for i, chunk in enumerate(chunks):
            embedding = response.data[i].embedding
            embedded_chunks.append(EmbeddedChunk(chunk=chunk, embedding=embedding))
            
        return embedded_chunks

    async def upsert_to_vectordb(
        self, chunks: list[EmbeddedChunk], manuscript_id: str, approved_by: str
    ) -> UpsertResult:
        """Upsert embedded chunks to the pgvector database."""
        if not chunks:
            return UpsertResult(inserted_rows=0)

        if not self.db_url:
            logger.error("PGVECTOR_URL or DATABASE_URL not set.")
            return UpsertResult(inserted_rows=0)

        try:
            import asyncpg
            # pyrefly: ignore [missing-import]
            from pgvector.asyncpg import register_vector
            
            conn = await asyncpg.connect(self.db_url)
            await register_vector(conn)
            
            inserted = 0
            for ec in chunks:
                chunk_id = str(uuid.uuid4())
                await conn.execute(
                    """
                    INSERT INTO manuscript_embeddings 
                        (id, manuscript_id, chunk_text, embedding, language, approved_by)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    """,
                    chunk_id,
                    manuscript_id,
                    ec.chunk.text,
                    ec.embedding,
                    ec.chunk.language,
                    approved_by
                )
                inserted += 1
                
            await conn.close()
            return UpsertResult(inserted_rows=inserted)
            
        except Exception as e:
            logger.error("Failed to upsert to vectordb: %s", e)
            raise

    async def delete_manuscript(self, manuscript_id: str) -> None:
        """Soft delete a manuscript's embeddings."""
        if not self.db_url:
            return
            
        try:
            import asyncpg
            conn = await asyncpg.connect(self.db_url)
            await conn.execute(
                "UPDATE manuscript_embeddings SET is_active = FALSE WHERE manuscript_id = $1",
                manuscript_id
            )
            await conn.close()
        except Exception as e:
            logger.error("Failed to soft-delete manuscript: %s", e)
            raise
