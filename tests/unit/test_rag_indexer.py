from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipelines.rag_indexer import Chunk, RAGIndexer


def test_chunk_text_geez_punctuation():
    """Verify chunking splits correctly on Ge'ez full stop ።"""
    indexer = RAGIndexer()

    # Each "ቃል ።" after splitting becomes "ቃል።" (1 word per sentence).
    # 100 sentences × 1 word = 100 words.
    # Target is 90 words per chunk → chunk1: 90 sentences, chunk2: 10 sentences.
    text = "ቃል ። " * 100

    chunks = indexer.chunk_text(text, language="geez")

    assert len(chunks) == 2
    assert chunks[0].language == "geez"

    # Punctuation must be preserved in every chunk
    assert "።" in chunks[0].text
    assert "።" in chunks[1].text


def test_chunk_text_mixed_punctuation():
    """Verify chunking also splits on ፤ (Ge'ez semicolon)."""
    indexer = RAGIndexer()

    text = "ሰላም ለኪ ፤ ወለተ ማርያም ።"
    chunks = indexer.chunk_text(text, language="geez")

    assert len(chunks) == 1
    assert "፤" in chunks[0].text
    assert "።" in chunks[0].text


@pytest.mark.asyncio
async def test_embed_and_upsert():
    """Mock OpenAI + asyncpg and verify embed + upsert row count."""
    indexer = RAGIndexer()
    indexer.db_url = "postgresql://test:test@localhost:5432/test"
    indexer.openai_key = "test_key"

    chunks = [
        Chunk(text="Chunk 1", language="geez"),
        Chunk(text="Chunk 2", language="geez"),
    ]

    # Mock OpenAI client
    mock_openai = MagicMock()
    mock_response = MagicMock()

    mock_data_1 = MagicMock()
    mock_data_1.embedding = [0.1] * 1536
    mock_data_2 = MagicMock()
    mock_data_2.embedding = [0.2] * 1536

    mock_response.data = [mock_data_1, mock_data_2]
    mock_openai.embeddings.create = AsyncMock(return_value=mock_response)
    indexer._openai_client = mock_openai

    # 1. Test embed
    embedded = await indexer.embed_chunks(chunks)
    assert len(embedded) == 2
    assert embedded[0].embedding == [0.1] * 1536
    assert embedded[1].embedding == [0.2] * 1536
    mock_openai.embeddings.create.assert_called_once()

    # 2. Test upsert — mock asyncpg and pgvector at import level
    mock_conn = AsyncMock()
    mock_asyncpg = MagicMock()
    mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

    mock_pgvector_asyncpg = MagicMock()
    mock_pgvector_asyncpg.register_vector = AsyncMock()

    with patch.dict(sys.modules, {
        "asyncpg": mock_asyncpg,
        "pgvector": MagicMock(),
        "pgvector.asyncpg": mock_pgvector_asyncpg,
    }):
        result = await indexer.upsert_to_vectordb(
            chunks=embedded,
            manuscript_id="manu_123",
            approved_by="qa_user",
        )

        assert result.inserted_rows == 2
        mock_asyncpg.connect.assert_called_once_with(indexer.db_url)
        mock_pgvector_asyncpg.register_vector.assert_called_once_with(mock_conn)
        assert mock_conn.execute.call_count == 2
        mock_conn.close.assert_called_once()
