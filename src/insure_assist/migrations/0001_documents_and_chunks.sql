-- 0001: source documents and their searchable chunks.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per PDF. sha256 lets ingestion skip unchanged files and replace changed ones.
CREATE TABLE documents (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_name    text        NOT NULL UNIQUE,
    sha256       char(64)    NOT NULL,
    insurer      text        NOT NULL,
    plan_name    text        NOT NULL,
    doc_type     text        NOT NULL CHECK (doc_type IN ('wording', 'brochure')),
    page_count   integer     NOT NULL CHECK (page_count > 0),
    ingested_at  timestamptz NOT NULL DEFAULT now()
);

-- One row per chunk of text. Deleting a document deletes its chunks.
CREATE TABLE chunks (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id      bigint  NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index      integer NOT NULL,
    page             integer NOT NULL CHECK (page > 0),
    content          text    NOT NULL,
    -- Which model made the vector: vectors from different models must never be compared
    embedding_model  text    NOT NULL,
    embedding        vector(384) NOT NULL,
    -- Keyword search column, kept in sync by Postgres itself
    tsv              tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

-- Meaning search: approximate nearest neighbours by cosine distance
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
-- Keyword search
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);
-- Fast "all chunks of this document" for deletes and filters
CREATE INDEX chunks_document_id ON chunks (document_id);
