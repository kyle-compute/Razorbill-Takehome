"""SQLAlchemy models for RAG database."""

from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, Text, ForeignKey, TIMESTAMP, ARRAY, Index, Date
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector
import uuid

Base = declarative_base()


class Document(Base):
    """Policy document table - one row per policy version."""

    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    policy_id = Column(String, nullable=False, index=True)
    version_date = Column(Date, nullable=False, index=True)
    title = Column(Text, nullable=False)
    category = Column(String, nullable=False, index=True)

    # Medical codes
    codes_hcpcs = Column(ARRAY(String), default=list)
    codes_cpt = Column(ARRAY(String), default=list)

    # Keywords and metadata
    keywords = Column(JSONB, default=dict)
    page_url = Column(Text)
    pdf_url = Column(Text)

    created_at = Column(TIMESTAMP, default=datetime.utcnow)

    # Relationship
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")

    # Composite unique constraint
    __table_args__ = (
        Index('idx_policy_version', 'policy_id', 'version_date', unique=True),
    )


class Chunk(Base):
    """Document chunk table - sub-chunks with embeddings."""

    __tablename__ = "chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)

    # Chunk position and parent tracking
    chunk_index = Column(Integer, nullable=False)
    parent_chunk_id = Column(String, nullable=False)
    section = Column(Text)
    page = Column(Integer)

    # Content
    text = Column(Text, nullable=False)

    # Search fields
    embedding = Column(Vector(768))  # BioBERT embedding dimension

    # Metadata from parent chunk
    chunk_metadata = Column(JSONB, default=dict)  # thresholds, conditions, logic, negations

    created_at = Column(TIMESTAMP, default=datetime.utcnow)

    # Relationship
    document = relationship("Document", back_populates="chunks")

    # Indexes
    __table_args__ = (
        Index('idx_document_chunks', 'document_id', 'chunk_index'),
        Index('idx_parent_chunk', 'parent_chunk_id'),
        # Vector index created separately (HNSW)
        # Full-text search index created separately (GIN on tsvector)
    )
