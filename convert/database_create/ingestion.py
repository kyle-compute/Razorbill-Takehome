"""Main ingestion pipeline for loading chunks into PostgreSQL."""

import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from sqlalchemy.dialects.postgresql import insert

from models import Document, Chunk
from config import get_session
from rechunker import TokenChunker
from embedder import BioBERTEmbedder


def ingest_chunks(
    chunks_dir: Path,
    chunk_size: int = 256,
    overlap: int = 32,
    batch_size: int = 100,
    limit: int | None = None
):
    """Ingest chunk files into database.

    Args:
        chunks_dir: Directory containing chunk JSON files
        chunk_size: Token size for rechunking
        overlap: Token overlap for rechunking
        batch_size: Number of chunks to insert at once
        limit: Optional limit on number of files to process
    """
    # Initialize tools
    print("Loading BioBERT model...")
    embedder = BioBERTEmbedder()

    print("Loading tokenizer...")
    chunker = TokenChunker()

    # Find chunk files
    chunk_files = sorted(Path(chunks_dir).glob("*.json"))
    if limit:
        chunk_files = chunk_files[:limit]

    print(f"\nProcessing {len(chunk_files)} chunk files...")

    total_docs = 0
    total_chunks = 0

    for chunk_file in tqdm(chunk_files, desc="Ingesting files"):
        with open(chunk_file) as f:
            chunks = json.load(f)

        if not chunks:
            continue

        # Extract document metadata from first chunk
        first_chunk = chunks[0]
        doc_metadata = {
            "policy_id": first_chunk["policy_id"],
            "version_date": datetime.strptime(first_chunk["version_date"], "%Y-%m-%d").date(),
            "title": first_chunk["title"],
            "category": first_chunk["category"],
            "codes_hcpcs": first_chunk["codes"]["hcpcs"],
            "codes_cpt": first_chunk["codes"]["cpt"],
            "keywords": first_chunk["keywords"],
            "page_url": first_chunk.get("page_url"),
            "pdf_url": first_chunk.get("pdf_url"),
        }

        # Upsert document
        with get_session() as session:
            stmt = insert(Document).values(**doc_metadata)
            stmt = stmt.on_conflict_do_update(
                index_elements=["policy_id", "version_date"],
                set_=doc_metadata
            )
            result = session.execute(stmt)
            session.flush()

            # Get document ID
            doc = session.query(Document).filter_by(
                policy_id=doc_metadata["policy_id"],
                version_date=doc_metadata["version_date"]
            ).first()
            doc_id = doc.id

        # Process each parent chunk
        batch_chunks = []
        batch_texts = []

        for parent_chunk in chunks:
            # Rechunk text
            sub_chunks = chunker.chunk_text(parent_chunk["text"], chunk_size, overlap)

            for idx, sub_chunk_text in enumerate(sub_chunks):
                batch_texts.append(sub_chunk_text)
                batch_chunks.append({
                    "document_id": doc_id,
                    "chunk_index": idx,
                    "parent_chunk_id": parent_chunk["chunk_id"],
                    "section": parent_chunk["section"],
                    "page": parent_chunk["page"],
                    "text": sub_chunk_text,
                    "chunk_metadata": {
                        "thresholds": parent_chunk.get("thresholds", {}),
                        "conditions": parent_chunk.get("conditions", []),
                        "logic": parent_chunk.get("logic", {}),
                        "negations": parent_chunk.get("negations", []),
                    }
                })

        # Generate embeddings for all sub-chunks
        embeddings = embedder.embed(batch_texts, batch_size=32)

        # Add embeddings to chunk data
        for chunk_data, embedding in zip(batch_chunks, embeddings):
            chunk_data["embedding"] = embedding

        # Batch insert
        with get_session() as session:
            session.bulk_insert_mappings(Chunk, batch_chunks)

        total_docs += 1
        total_chunks += len(batch_chunks)

    print(f"\n✓ Ingestion complete!")
    print(f"  Documents: {total_docs}")
    print(f"  Chunks: {total_chunks}")
