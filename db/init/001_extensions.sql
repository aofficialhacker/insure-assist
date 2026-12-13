-- Runs once when the database volume is first created.
-- pgvector: stores embeddings and searches them by similarity.
CREATE EXTENSION IF NOT EXISTS vector;
