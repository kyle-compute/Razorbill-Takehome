"""Entry point script for running ingestion pipeline."""

import argparse
from pathlib import Path
from ingestion import ingest_chunks


def main():
    """Run ingestion with CLI arguments."""
    parser = argparse.ArgumentParser(description="Ingest chunk files into PostgreSQL + pgvector")

    parser.add_argument(
        "--chunks-dir",
        type=str,
        default="../RAG/chunks",
        help="Directory containing chunk JSON files"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Token size for rechunking (default: 256)"
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=32,
        help="Token overlap for rechunking (default: 32)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of chunks to insert at once (default: 100)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of files to process (default: all)"
    )

    args = parser.parse_args()

    # Validate directory
    chunks_dir = Path(args.chunks_dir)
    if not chunks_dir.exists():
        print(f"Error: Directory not found: {chunks_dir}")
        return

    # Run ingestion
    ingest_chunks(
        chunks_dir=chunks_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
