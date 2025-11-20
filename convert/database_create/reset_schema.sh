#!/bin/bash

# ============================================================
# Reset PostgreSQL schema (DROP + CREATE)
# WARNING: This will delete all data!
# Usage: ./reset_schema.sh
# ============================================================

set -e

# Load environment variables
if [ -f ../.env ]; then
    export $(cat ../.env | grep -v '^#' | xargs)
else
    DB_NAME=${DB_NAME:-rag_db}
    DB_USER=${DB_USER:-rag_user}
fi

CONTAINER_NAME="rag_postgres"

echo "============================================================"
echo "⚠️  WARNING: RESET DATABASE SCHEMA"
echo "============================================================"
echo "This will DROP all tables and data!"
echo "Database: $DB_NAME"
echo ""
read -p "Are you sure? (yes/no): " confirm

if [ "$confirm" != "yes" ]; then
    echo "Aborted."
    exit 0
fi

echo ""
echo "🗑️  Dropping existing tables..."

docker exec -i $CONTAINER_NAME psql -U $DB_USER -d $DB_NAME <<-EOF
    DROP TABLE IF EXISTS chunks CASCADE;
    DROP TABLE IF EXISTS documents CASCADE;
    DROP FUNCTION IF EXISTS hybrid_search CASCADE;
    DROP FUNCTION IF EXISTS filtered_hybrid_search CASCADE;
EOF

echo "✓ Tables dropped"
echo ""
echo "🔧 Creating fresh schema..."

./create_schema.sh

echo ""
echo "✓ Schema reset complete!"
