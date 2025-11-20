# RAG Database Engineering Take-Home Assignment

## Overview

Build a containerized vector database service that enables semantic search over medical insurance policy documents. The service should be accessible via REST API and support multiple insurance providers.

**Time expectation** roughly <3 hours, if it takes longer we encourage you to not spend your entire day on an arbitrary takehome assignment and just submit what you have.

It took me 3 hours doing this for the first time, so it should be a similar time frame.

---

## Example architecture

## Architecture

```
┌─────────────────────────────────────────────────────────────-┐
│                      User Query                              │
│  "Patient had emergency helicopter for MI, code A0431 denied"│
└─────────────────────────┬──────────────────────────────────-─┘
                          │
                          ▼
        ┌─────────────────────────────────────┐
        │    Hybrid Search                    │
        │  - Match code: A0431                │
        │  - Match keywords: emergency, MI    │
        │  - Semantic: cardiac emergency      │
        └─────────────────┬───────────────────┘
                          │
                          ▼
        ┌─────────────────────────────────────┐
        │       Find specific policy          │
        │   ADM1001.005 (Ambulance Services)  │
        └─────────────────┬───────────────────┘
                          │
                          ▼
        ┌─────────────────────────────────────┐
        │  Load Full Document Chunks          │
        │  - Coverage criteria                │
        │  - Medical necessity requirements   │
        └─────────────────┬───────────────────┘
                          │
                          ▼
        ┌─────────────────────────────────────┐
        │  Agent Analyzes Criteria vs Patient │
        │  → Determine if denial is valid     │
        └─────────────────────────────────────┘
```

### Example Output


### CLI Demo

Provide a simple CLI python script demonstrating:
- Ingesting sample data
- Performing searches with different filters
- Showing results with scores and metadata


**User Query Example**
```bash
python cli.py search "Patient had emergency helicopter for MI, code A0431 denied" --insurer BCBS
```

**API Response**:
```json
{
  "results": [
    {
      "policy_id": "ADM1001.005",
      "insurer": "BCBS",
      "category": "administrative",
      "title": "Ambulance and Transport Services",
      "chunk_text": "Emergency air ambulance transport services from the site of accident, injury or illness may be considered medically necessary when the criteria for Emergency Ground Ambulance Transport in Section I are met, AND the patient is in critical condition and/or has unstable vital signs, respiratory status or cardiac status, including but not limited to ONE of the following conditions:\n\n• Intracranial bleeding requiring emergent intervention;\n• Cardiogenic shock;\n• Acute myocardial infarction requiring emergent intervention;\n• Burns requiring immediate treatment in a Burn Center;\n...\n\nAND ONE of the following:\n• The point of pick-up is inaccessible by land vehicle, or ground ambulance transport is precluded due to adverse weather and/or road conditions (e.g., flooding, ice, or snow); OR\n• Transportation by ground ambulance poses a threat to the patient's survival or seriously endangers the patient's health due to the time, distance or lack of availability for transportation by ground. As a general rule, the time and distance requirement is met if the total estimated time for transportation from the site of accident, injury, or illness is projected to be at least 30 minutes shorter for air ambulance than for ground ambulance.",
      "section": "Coverage - Emergency Air Ambulance",
      "page_number": 2,
      "similarity_score": 0.92,
      "metadata": {
        "codes_mentioned": ["A0430", "A0431", "A0435", "A0436"],
        "conditions_mentioned": ["acute myocardial infarction", "intracranial bleeding", "cardiogenic shock"],
        "coverage_type": "criteria"
      }
    },
    {
      "policy_id": "ADM1001.005",
      "insurer": "BCBS",
      "category": "administrative",
      "title": "Ambulance and Transport Services",
      "chunk_text": "The following ground or air transport services are considered not medically necessary:\n• Services for which the criteria listed above have not been met;\n• Services are for a patient that has been legally pronounced dead prior to the ambulance being called;\n• Transport services such as those provided by medical vans or commercial transportation.",
      "section": "Coverage - Other",
      "page_number": 5,
      "similarity_score": 0.76,
      "metadata": {
        "coverage_type": "not_eligible"
      }
    }
  ],
  "query_metadata": {
    "total_results": 2,
    "search_time_ms": 145,
    "filters_applied": {
      "insurer": null,
      "category": null,
      "codes": null
    }
  }
}
```

# Demonstrates specific domain knowledge and abstraction:
1. **Matches the specific HCPCS code** (A0431 - helicopter ambulance)
2. **Identifies semantic concepts** ("MI" → "acute myocardial infarction")
3. **Retrieves exact coverage criteria** with all medical necessity requirements
4. **Returns actionable context** for claim denial analysis including the 30-minute rule for air vs ground transport





## Background

We have scraped medical policy documents from various insurance providers. Your task is to transform the json into a searchable vector database (architecturally should be capable of supporting multiple insurance providers) for a RAG system for analyzing insurance claim denials.

## Sidenote

If you don't like how the data is presented, all the PDFs are provided with the basic extraction code

---

## Programming style contraints
- Do it however you'd like, your own personal programming style is encouraged

## Requirements

### 1. Data Ingestion Pipeline

- Parse the provided extracted policy data (JSON format - one file per policy containing full text)
- Design and implement your own chunking strategy (consider chunk size, overlap, section boundaries)
- Generate vector embeddings for each chunk
- Store in PostgreSQL with pgvector extension

**Embedding Model:** Your choice. We recommend biomedical embedding models (BioBERT, PubMedBERT, etc.) given the medical domain, but any reasonable choice with justification is acceptable. We have our own fine-tuned model, so don't stress about finding the perfect match. 

If you need GPU credits to some cloud service for the embeddings, let Kyle know 

### 2. Database Schema

Design a schema that supports:
- Multiple insurance providers (e.g., BCBS, Aetna, UnitedHealthcare)
- Policy metadata (policy ID, title, category, effective dates)
- Medical codes (CPT, HCPCS, ICD-10)
- Chunk-level data with embeddings
- Efficient filtering and search

Consider which PostgreSQL data types are most appropriate for complex, nested metadata fields.

### 3. Search Functionality

Implement search that supports:
- Vector similarity search
- Filtering by insurer, category, medical codes
- Returning relevant metadata with results


### 4. API Service

Build a FastAPI service with endpoints:

```
POST /search
  - query: string (search text)
  - insurer: string (optional filter)
  - category: string (optional filter)
  - codes: list[string] (optional filter)
  - limit: int (default 10)

GET /health
  - Returns service health status

GET /insurers
  - Returns list of available insurers in database
```

### 5. Containerization

Provide a `docker-compose.yml` that runs:
- PostgreSQL with pgvector
- Your API service
- Any necessary initialization/migration

Should be runnable with: `docker-compose up`


---

## Deliverables

1. **Source code** - All Python code, Dockerfiles, docker-compose.yml
2. **Schema** - SQL schema file or migration scripts
3. **README** - Setup instructions, architecture decisions, API documentation
4. **CLI demo** - Working demonstration of ingestion and search

---



## Evaluation Criteria

### Technical Implementation (50%)
- Correct use of pgvector and PostgreSQL features
- Appropriate schema design for the use case
- Efficient search implementation
- Clean, well-organized code

### Architecture & Design (25%)
- Sensible chunking strategy
- Appropriate data type choices
- Scalable design that handles multiple insurers cleanly
- API design

### Documentation & Usability (15%)
- Clear setup instructions
- Documented design decisions and tradeoffs
- API documentation

### Bonus Points (15%)
- Hybrid search (vector + keyword)
- Unit/integration tests
- Performance considerations (indexing, connection pooling)
- Error handling and edge cases

---

## Sample Data

You will be provided with:
- Extracted policy documents (JSON format) - one file per policy containing full extracted text and basic metadata
- Each file contains the complete policy text - chunking is up to you

The provided data is from a single insurer (BCBS). For the multi-insurer requirement, simulate multiple insurers by tagging subsets of the data with different insurer names (e.g., split the policies and label half as "Aetna").

---

## Hints

- Think carefully about what metadata needs to be searchable vs. just stored
- Consider how medical codes (CPT, HCPCS) should be indexed for filtering
- Policy documents often have hierarchical structure (sections, subsections) - preserve this
- The same policy may have multiple versions over time

---

## Submission

- GitHub repository (private, add us as collaborators) OR zip file
- Include any environment variables needed (use `.env.example`)
- Ensure `docker-compose up` works from a clean state

---

## Questions?

If you have questions about requirements, please ask. We're evaluating your engineering skills, not capacity to read our minds.
