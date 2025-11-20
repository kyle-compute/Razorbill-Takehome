#!/bin/bash

# ============================================================
# Create PostgreSQL + pgvector schema for RAG database
# Usage: ./create_schema.sh
# ============================================================

set -e  # Exit on error

# Load environment variables
if [ -f ../.env ]; then
    export $(cat ../.env | grep -v '^#' | xargs)
else
    echo "⚠ Warning: .env file not found, using defaults"
    DB_NAME=${DB_NAME:-rag_db}
    DB_USER=${DB_USER:-rag_user}
    DB_PASSWORD=${DB_PASSWORD:-rag_password}
fi

# Container name
CONTAINER_NAME="rag_postgres"

echo "============================================================"
echo "Creating RAG Database Schema"
echo "============================================================"
echo "Database: $DB_NAME"
echo "User: $DB_USER"
echo "Container: $CONTAINER_NAME"
echo ""

# Check if container is running
if ! docker ps | grep -q $CONTAINER_NAME; then
    echo "❌ Error: Container '$CONTAINER_NAME' is not running"
    echo "   Start it with: docker compose up -d postgres"
    exit 1
fi

echo "✓ Container is running"
echo ""

# Copy schema file into container
echo "📋 Copying schema.sql to container..."
docker cp schema.sql $CONTAINER_NAME:/tmp/schema.sql

# Execute schema
echo "🔧 Creating database schema..."
docker exec -i $CONTAINER_NAME psql -U $DB_USER -d $DB_NAME < schema.sql

echo ""
echo "============================================================"
echo "✓ Schema Created Successfully!"
echo "============================================================"
echo ""
echo "Tables created:"
echo "  - documents (policy-level metadata)"
echo "  - chunks (vectorized text with embeddings)"
echo ""
echo "Indexes created:"
echo "  - HNSW index for vector similarity"
echo "  - GIN index for full-text search"
echo "  - B-tree indexes for filtering"
echo ""
echo "Functions created:"
echo "  - hybrid_search()"
echo "  - filtered_hybrid_search()"
echo ""
echo "Next steps:"
echo "  1. pip install -r requirements.txt"
echo "  2. python run_ingest.py --limit 5    # Test with 5 files"
echo "  3. python run_ingest.py              # Full ingestion"
echo ""
