"""Initialize database schema with tables, extensions, and indexes."""

from sqlalchemy import text
from models import Base
from config import engine, get_session


def create_extensions():
    """Create required PostgreSQL extensions."""
    with get_session() as session:
        session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        print("✓ Created pgvector extension")


def create_tables():
    """Create all tables from models."""
    Base.metadata.create_all(bind=engine)
    print("✓ Created tables: documents, chunks")


def create_indexes():
    """Create vector and full-text search indexes."""
    with get_session() as session:
        # HNSW index for vector similarity search
        session.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """))
        print("✓ Created HNSW index on chunks.embedding")

        # GIN index for full-text search
        session.execute(text("""
            ALTER TABLE chunks ADD COLUMN IF NOT EXISTS fts tsvector
            GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
        """))
        session.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_chunks_fts
            ON chunks USING gin(fts)
        """))
        print("✓ Created GIN index on chunks.fts (full-text search)")


def create_hybrid_search_function():
    """Create RRF (Reciprocal Rank Fusion) function for hybrid search."""
    with get_session() as session:
        session.execute(text("""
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
                    SELECT chunks.id, chunks.text,
                           ROW_NUMBER() OVER (ORDER BY chunks.embedding <=> query_embedding) AS rank
                    FROM chunks
                    ORDER BY chunks.embedding <=> query_embedding
                    LIMIT match_count * 2
                ),
                fulltext AS (
                    SELECT chunks.id, chunks.text,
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
        """))
        print("✓ Created hybrid_search() function (RRF)")


def initialize_database():
    """Run all initialization steps."""
    print("Initializing database...")
    create_extensions()
    create_tables()
    create_indexes()
    create_hybrid_search_function()
    print("\nDatabase initialization complete!")


if __name__ == "__main__":
    initialize_database()
