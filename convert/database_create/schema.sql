-- ============================================================
-- Medical Policy RAG Database Schema
-- PostgreSQL + pgvector for hybrid search
-- ============================================================

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================
-- DOCUMENTS TABLE
-- Policy-level metadata (no vectors)
-- One row per policy version
-- ============================================================

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    -- Policy identification
    policy_id TEXT NOT NULL,
    version_date DATE NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL,

    -- Medical procedure codes
    codes_hcpcs TEXT[] DEFAULT '{}',
    codes_cpt TEXT[] DEFAULT '{}',

    -- Keywords for filtering/search
    keywords JSONB DEFAULT '{}'::jsonb,

    -- Policy URLs
    page_url TEXT,
    pdf_url TEXT,

    -- Timestamps
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,

    -- Constraints
    CONSTRAINT unique_policy_version UNIQUE (policy_id, version_date)
);

-- Indexes for filtering
CREATE INDEX IF NOT EXISTS idx_documents_policy_id ON documents(policy_id);
CREATE INDEX IF NOT EXISTS idx_documents_version_date ON documents(version_date);
CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category);

-- GIN index for JSONB keywords
CREATE INDEX IF NOT EXISTS idx_documents_keywords ON documents USING gin(keywords);

-- Array indexes for code filtering
CREATE INDEX IF NOT EXISTS idx_documents_codes_hcpcs ON documents USING gin(codes_hcpcs);
CREATE INDEX IF NOT EXISTS idx_documents_codes_cpt ON documents USING gin(codes_cpt);

COMMENT ON TABLE documents IS 'Policy-level metadata without embeddings';
COMMENT ON COLUMN documents.category IS 'Policy category: administrative, medicine, surgery, radiology, rx, dme, therapy, mental, ob-gyn, other';
COMMENT ON COLUMN documents.codes_hcpcs IS 'HCPCS procedure codes (e.g., A0431)';
COMMENT ON COLUMN documents.codes_cpt IS 'CPT procedure codes';
COMMENT ON COLUMN documents.keywords IS 'JSON with conditions, procedures, coverage_terms arrays';

-- ============================================================
-- CHUNKS TABLE
-- Vectorized text chunks (256 tokens) with embeddings
-- Many rows per document
-- ============================================================

CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    -- Link to parent document
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,

    -- Chunk position
    chunk_index INTEGER NOT NULL,
    parent_chunk_id TEXT NOT NULL,
    section TEXT,
    page INTEGER,

    -- Content
    text TEXT NOT NULL,

    -- Full-text search (auto-generated)
    fts TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,

    -- Vector embedding (768-dimensional BioBERT)
    embedding VECTOR(768),

    -- Decision-relevant metadata
    chunk_metadata JSONB DEFAULT '{}'::jsonb,

    -- Timestamps
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- B-tree indexes for filtering
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_chunk ON chunks(parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_index ON chunks(document_id, chunk_index);

-- GIN index for full-text search (BM25)
CREATE INDEX IF NOT EXISTS idx_chunks_fts ON chunks USING gin(fts);

-- HNSW index for vector similarity search
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index for metadata filtering
CREATE INDEX IF NOT EXISTS idx_chunks_chunk_metadata ON chunks USING gin(chunk_metadata);

COMMENT ON TABLE chunks IS 'Vectorized text chunks (256 tokens) with embeddings for hybrid search';
COMMENT ON COLUMN chunks.embedding IS 'BioBERT embedding (768 dimensions) for semantic search';
COMMENT ON COLUMN chunks.fts IS 'Full-text search vector for BM25 ranking';
COMMENT ON COLUMN chunks.chunk_metadata IS 'JSON with thresholds, conditions, logic, negations from parent chunk';

-- ============================================================
-- HYBRID SEARCH FUNCTION
-- Combines vector similarity + BM25 using RRF (Reciprocal Rank Fusion)
-- ============================================================

CREATE OR REPLACE FUNCTION hybrid_search(
    query_text TEXT,
    query_embedding VECTOR(768),
    match_count INT DEFAULT 10,
    full_text_weight FLOAT DEFAULT 1.0,
    semantic_weight FLOAT DEFAULT 1.0
)
RETURNS TABLE (
    id UUID,
    chunk_text TEXT,
    score FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    WITH semantic AS (
        SELECT
            chunks.id,
            chunks.text,
            ROW_NUMBER() OVER (ORDER BY chunks.embedding <=> query_embedding) AS rank
        FROM chunks
        ORDER BY chunks.embedding <=> query_embedding
        LIMIT match_count * 2
    ),
    fulltext AS (
        SELECT
            chunks.id,
            chunks.text,
            ROW_NUMBER() OVER (ORDER BY ts_rank(chunks.fts, plainto_tsquery('english', query_text)) DESC) AS rank
        FROM chunks
        WHERE chunks.fts @@ plainto_tsquery('english', query_text)
        ORDER BY ts_rank(chunks.fts, plainto_tsquery('english', query_text)) DESC
        LIMIT match_count * 2
    )
    SELECT
        COALESCE(semantic.id, fulltext.id) AS id,
        COALESCE(semantic.text, fulltext.text) AS chunk_text,
        (COALESCE(1.0 / (60 + semantic.rank), 0.0) * semantic_weight +
         COALESCE(1.0 / (60 + fulltext.rank), 0.0) * full_text_weight) AS score
    FROM semantic
    FULL OUTER JOIN fulltext ON semantic.id = fulltext.id
    ORDER BY score DESC
    LIMIT match_count;
END;
$$;

COMMENT ON FUNCTION hybrid_search IS 'Hybrid search combining vector similarity and BM25 full-text using RRF';

-- ============================================================
-- FILTERED HYBRID SEARCH FUNCTION
-- Pre-filters by category/codes before hybrid search
-- ============================================================

CREATE OR REPLACE FUNCTION filtered_hybrid_search(
    query_text TEXT,
    query_embedding VECTOR(768),
    filter_category TEXT DEFAULT NULL,
    filter_codes TEXT[] DEFAULT NULL,
    match_count INT DEFAULT 10
)
RETURNS TABLE (
    chunk_id UUID,
    chunk_text TEXT,
    document_title TEXT,
    policy_id TEXT,
    category TEXT,
    score FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    WITH filtered_chunks AS (
        SELECT c.id, c.text, c.embedding, c.fts, d.title, d.policy_id, d.category
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE
            (filter_category IS NULL OR d.category = filter_category)
            AND (filter_codes IS NULL OR d.codes_hcpcs && filter_codes)
    ),
    semantic AS (
        SELECT
            id, text, title, policy_id, category,
            ROW_NUMBER() OVER (ORDER BY embedding <=> query_embedding) AS rank
        FROM filtered_chunks
        ORDER BY embedding <=> query_embedding
        LIMIT match_count * 2
    ),
    fulltext AS (
        SELECT
            id, text, title, policy_id, category,
            ROW_NUMBER() OVER (ORDER BY ts_rank(fts, plainto_tsquery('english', query_text)) DESC) AS rank
        FROM filtered_chunks
        WHERE fts @@ plainto_tsquery('english', query_text)
        ORDER BY ts_rank(fts, plainto_tsquery('english', query_text)) DESC
        LIMIT match_count * 2
    )
    SELECT
        COALESCE(semantic.id, fulltext.id) AS chunk_id,
        COALESCE(semantic.text, fulltext.text) AS chunk_text,
        COALESCE(semantic.title, fulltext.title) AS document_title,
        COALESCE(semantic.policy_id, fulltext.policy_id) AS policy_id,
        COALESCE(semantic.category, fulltext.category) AS category,
        (COALESCE(1.0 / (60 + semantic.rank), 0.0) +
         COALESCE(1.0 / (60 + fulltext.rank), 0.0)) AS score
    FROM semantic
    FULL OUTER JOIN fulltext ON semantic.id = fulltext.id
    ORDER BY score DESC
    LIMIT match_count;
END;
$$;

COMMENT ON FUNCTION filtered_hybrid_search IS 'Hybrid search with pre-filtering by category and/or procedure codes';

-- ============================================================
-- EXAMPLE QUERIES
-- ============================================================

-- Example 1: Vector similarity search only
-- SELECT text, embedding <=> '[0.1, 0.2, ...]' AS distance
-- FROM chunks
-- ORDER BY embedding <=> '[0.1, 0.2, ...]'
-- LIMIT 10;

-- Example 2: Full-text search only
-- SELECT text, ts_rank(fts, plainto_tsquery('emergency ambulance')) AS rank
-- FROM chunks
-- WHERE fts @@ plainto_tsquery('emergency ambulance')
-- ORDER BY rank DESC
-- LIMIT 10;

-- Example 3: Hybrid search
-- SELECT * FROM hybrid_search(
--     'What are criteria for emergency ambulance?',
--     '[0.1, 0.2, ...]',
--     10
-- );

-- Example 4: Filtered hybrid search (agent workflow)
-- SELECT * FROM filtered_hybrid_search(
--     'botulinum toxin coverage for migraine',
--     '[0.1, 0.2, ...]',
--     'rx',                    -- category filter
--     ARRAY['J0585'],          -- code filter
--     10
-- );

-- Example 5: Filter by category and codes
-- SELECT c.text, d.title, d.policy_id
-- FROM chunks c
-- JOIN documents d ON c.document_id = d.id
-- WHERE d.category = 'surgery'
--   AND d.codes_hcpcs && ARRAY['12345', '67890']
--   AND c.embedding <=> '[0.1, 0.2, ...]' < 0.5
-- ORDER BY c.embedding <=> '[0.1, 0.2, ...]'
-- LIMIT 10;
