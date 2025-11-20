# RAG Database Ingestion

PostgreSQL + pgvector database setup for medical policy RAG system with hybrid search.

## Features

- **Re-chunking**: Splits existing chunks into 256-token pieces with 32-token overlap
- **BioBERT embeddings**: Medical-specialized embeddings (768 dimensions)
- **Hybrid search**: BM25 (full-text) + vector search with RRF fusion
- **Metadata preservation**: Inherits thresholds, conditions, logic from parent chunks

## Setup

### 1. Start PostgreSQL + pgvector

```bash
cd /home/tax/Desktop/razorbill/convert
cp .env.example .env  # Edit with your credentials
docker-compose up -d
```

### 2. Install Python dependencies

```bash
cd database_create
pip install -r requirements.txt
```

### 3. Initialize database schema

```bash
python init_db.py
```

This creates:
- Tables: `documents`, `chunks`
- Extensions: `pgvector`
- Indexes: HNSW (vector), GIN (full-text)
- Function: `hybrid_search()` (RRF)

### 4. Run ingestion

```bash
# Test with 5 files
python run_ingest.py --limit 5

# Full ingestion (all 476 files, ~30-40 minutes)
python run_ingest.py

# Custom settings
python run_ingest.py \
  --chunks-dir ../RAG/chunks \
  --chunk-size 256 \
  --overlap 32 \
  --batch-size 100
```

## Database Schema

### Documents table
```sql
- policy_id, version_date (composite key)
- title, category
- codes_hcpcs[], codes_cpt[]
- keywords (JSONB)
- page_url, pdf_url
```

### Chunks table
```sql
- document_id (FK)
- chunk_index, parent_chunk_id
- section, page
- text (rechunked, ~256 tokens)
- embedding (VECTOR(768))
- fts (TSVECTOR, auto-generated)
- metadata (JSONB: thresholds, conditions, logic, negations)
```

## Querying

### Vector search
```sql
SELECT text FROM chunks
ORDER BY embedding <=> '[0.1, 0.2, ...]'
LIMIT 10;
```

### Full-text search
```sql
SELECT text FROM chunks
WHERE fts @@ plainto_tsquery('emergency ambulance')
LIMIT 10;
```

### Hybrid search (recommended)
```sql
SELECT * FROM hybrid_search(
  'What are the criteria for emergency ambulance?',
  '[0.1, 0.2, ...]',  -- query embedding
  10,  -- match_count
  1.0,  -- full_text_weight
  1.0   -- semantic_weight
);
```

### Filter by metadata
```sql
SELECT * FROM chunks c
JOIN documents d ON c.document_id = d.id
WHERE d.category = 'administrative'
  AND d.codes_hcpcs && ARRAY['A0431']
  AND c.metadata->>'thresholds' ? '30_minutes';
```

## Architecture

```
476 chunk files (~3000 original chunks)
  ↓ Load JSON
  ↓ Upsert document
  ↓ Re-chunk text (256 tokens, 32 overlap)
  ↓ Generate BioBERT embeddings (768d)
  ↓ Batch insert chunks
  └→ ~10,000 sub-chunks ready for hybrid search
```

## Performance

- **Re-chunking**: ~2 minutes
- **Embedding**: ~20-30 minutes (CPU, 10k chunks)
- **Insertion**: ~2 minutes
- **Total**: ~30-40 minutes

Use GPU for faster embedding (5-10 minutes total).
