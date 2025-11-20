"""Example queries for RAG database."""

from config import get_session
from models import Document, Chunk
from embedder import BioBERTEmbedder
from sqlalchemy import text


def vector_search_example(query: str, limit: int = 5):
    """Example: Pure vector similarity search."""
    # Generate query embedding
    embedder = BioBERTEmbedder()
    query_embedding = embedder.embed([query])[0]

    with get_session() as session:
        results = session.execute(
            text("""
                SELECT c.text, c.section, d.title,
                       c.embedding <=> :query_embedding AS distance
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                ORDER BY c.embedding <=> :query_embedding
                LIMIT :limit
            """),
            {"query_embedding": query_embedding, "limit": limit}
        ).fetchall()

        print(f"\n=== Vector Search: '{query}' ===")
        for i, (text, section, title, distance) in enumerate(results, 1):
            print(f"\n{i}. {title} > {section}")
            print(f"   Distance: {distance:.4f}")
            print(f"   {text[:200]}...")


def fulltext_search_example(query: str, limit: int = 5):
    """Example: Pure BM25 full-text search."""
    with get_session() as session:
        results = session.execute(
            text("""
                SELECT c.text, c.section, d.title,
                       ts_rank(c.fts, plainto_tsquery('english', :query)) AS rank
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.fts @@ plainto_tsquery('english', :query)
                ORDER BY rank DESC
                LIMIT :limit
            """),
            {"query": query, "limit": limit}
        ).fetchall()

        print(f"\n=== Full-Text Search: '{query}' ===")
        for i, (text, section, title, rank) in enumerate(results, 1):
            print(f"\n{i}. {title} > {section}")
            print(f"   Rank: {rank:.4f}")
            print(f"   {text[:200]}...")


def hybrid_search_example(query: str, limit: int = 5):
    """Example: Hybrid search using RRF function."""
    # Generate query embedding
    embedder = BioBERTEmbedder()
    query_embedding = embedder.embed([query])[0]

    with get_session() as session:
        results = session.execute(
            text("""
                SELECT cs.chunk_text, cs.score, c.section, d.title
                FROM hybrid_search(:query_text, :query_embedding, :limit) cs
                JOIN chunks c ON c.id = cs.id
                JOIN documents d ON c.document_id = d.id
                ORDER BY cs.score DESC
            """),
            {
                "query_text": query,
                "query_embedding": query_embedding,
                "limit": limit
            }
        ).fetchall()

        print(f"\n=== Hybrid Search (RRF): '{query}' ===")
        for i, (text, score, section, title) in enumerate(results, 1):
            print(f"\n{i}. {title} > {section}")
            print(f"   Score: {score:.4f}")
            print(f"   {text[:200]}...")


def metadata_filter_example():
    """Example: Filter by chunk metadata."""
    with get_session() as session:
        results = session.execute(
            text("""
                SELECT c.text, c.section, d.title, c.chunk_metadata
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE d.category = 'administrative'
                  AND c.chunk_metadata ? 'thresholds'
                  AND c.chunk_metadata->'thresholds' ? '30_minutes'
                LIMIT 5
            """)
        ).fetchall()

        print(f"\n=== Chunk Metadata Filter: 30-minute threshold ===")
        for i, (text, section, title, chunk_metadata) in enumerate(results, 1):
            print(f"\n{i}. {title} > {section}")
            print(f"   Thresholds: {chunk_metadata.get('thresholds')}")
            print(f"   {text[:200]}...")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python query_example.py 'your search query'")
        print("\nOr run built-in examples:")
        print("  python query_example.py examples")
        sys.exit(1)

    if sys.argv[1] == "examples":
        hybrid_search_example("emergency ambulance criteria")
        metadata_filter_example()
    else:
        query = " ".join(sys.argv[1:])
        hybrid_search_example(query)
