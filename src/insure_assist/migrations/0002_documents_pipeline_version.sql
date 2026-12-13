-- 0002: record which version of the loading/chunking code produced a document's chunks.
-- Existing rows were made by the first version.
ALTER TABLE documents ADD COLUMN pipeline_version integer NOT NULL DEFAULT 1;
