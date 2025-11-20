"""Generate embeddings using BioBERT model."""

import torch
from transformers import AutoTokenizer, AutoModel
from typing import List
import numpy as np


class BioBERTEmbedder:
    """Generate embeddings using BioBERT model optimized for medical text."""

    def __init__(
        self,
        model_name: str = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb",
        device: str | None = None
    ):
        """Initialize BioBERT model and tokenizer.

        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

        print(f"BioBERT model loaded on {device}")

    def embed(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to process at once

        Returns:
            List of embeddings (768-dimensional vectors)
        """
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]

                # Tokenize
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                ).to(self.device)

                # Generate embeddings
                outputs = self.model(**encoded)

                # Mean pooling
                embeddings = self._mean_pooling(outputs, encoded["attention_mask"])

                # Normalize
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

                all_embeddings.extend(embeddings.cpu().numpy().tolist())

        return all_embeddings

    def _mean_pooling(self, model_output, attention_mask):
        """Apply mean pooling to token embeddings."""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask


def generate_embeddings(texts: List[str], embedder: BioBERTEmbedder | None = None) -> List[List[float]]:
    """Convenience function for generating embeddings.

    Args:
        texts: List of texts to embed
        embedder: Optional pre-initialized BioBERTEmbedder

    Returns:
        List of embedding vectors
    """
    if embedder is None:
        embedder = BioBERTEmbedder()

    return embedder.embed(texts)
