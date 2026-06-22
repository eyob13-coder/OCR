-- Enable the pgvector extension if it's not already installed
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the manuscript_embeddings table
CREATE TABLE IF NOT EXISTS manuscript_embeddings (
    id UUID PRIMARY KEY,
    manuscript_id TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    language TEXT NOT NULL,
    approved_by TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Index for faster vector similarity search
CREATE INDEX IF NOT EXISTS manuscript_embeddings_vec_idx 
ON manuscript_embeddings USING hnsw (embedding vector_cosine_ops);

-- Index for manuscript_id lookups (e.g., for deletion/updates)
CREATE INDEX IF NOT EXISTS manuscript_embeddings_manuscript_id_idx 
ON manuscript_embeddings (manuscript_id);
