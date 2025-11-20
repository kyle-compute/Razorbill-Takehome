"""Token-based text chunking with overlap."""

from transformers import AutoTokenizer


class TokenChunker:
    """Chunk text into fixed-size token windows with overlap."""

    def __init__(self, model_name: str = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"):
        """Initialize with tokenizer matching embedding model."""
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 256,
        overlap: int = 32
    ) -> list[str]:
        """Split text into chunks by token count with overlap.

        Args:
            text: Text to chunk
            chunk_size: Number of tokens per chunk
            overlap: Number of overlapping tokens between chunks

        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []

        # Tokenize full text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        if len(tokens) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(tokens):
            # Extract chunk tokens
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]

            # Decode tokens back to text
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text.strip())

            # Move forward by (chunk_size - overlap)
            if end >= len(tokens):
                break

            start += chunk_size - overlap

        return chunks


def rechunk_text(
    text: str,
    chunk_size: int = 256,
    overlap: int = 32,
    tokenizer: TokenChunker | None = None
) -> list[str]:
    """Convenience function for chunking text.

    Args:
        text: Text to chunk
        chunk_size: Number of tokens per chunk
        overlap: Number of overlapping tokens
        tokenizer: Optional pre-initialized TokenChunker

    Returns:
        List of text chunks
    """
    if tokenizer is None:
        tokenizer = TokenChunker()

    return tokenizer.chunk_text(text, chunk_size, overlap)
