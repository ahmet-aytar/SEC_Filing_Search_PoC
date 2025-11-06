"""
Embedding generation using Pinecone Inference API with llama-text-embed-v2
"""
from pinecone import Pinecone
from typing import List, Dict
import numpy as np
from tqdm import tqdm
import time

from config.config import PINECONE_API_KEY, EMBEDDING_CONFIG, PINECONE_EMBEDDING_MODEL


class PineconeEmbedder:
    """
    Generate embeddings using Pinecone Inference API with llama-text-embed-v2 model
    """

    def __init__(self, api_key: str = PINECONE_API_KEY):
        """
        Initialize Pinecone Inference client

        Args:
            api_key: Pinecone API key
        """
        self.pc = Pinecone(api_key=api_key)
        self.model = PINECONE_EMBEDDING_MODEL or "llama-text-embed-v2"
        self.batch_size = EMBEDDING_CONFIG["batch_size"]
        self.dimension = EMBEDDING_CONFIG["dimension"]

    def embed_text(self, text: str, input_type: str = "passage") -> List[float]:
        """
        Generate embedding for a single text

        Args:
            text: Input text
            input_type: "passage" for documents, "query" for queries

        Returns:
            Embedding vector
        """
        result = self.pc.inference.embed(
            model=self.model,
            inputs=[text],
            parameters={"input_type": input_type}
        )
        return result[0]['values']

    def embed_texts(self, texts: List[str],
                   input_type: str = "passage",
                   show_progress: bool = True) -> List[List[float]]:
        """
        Generate embeddings for multiple texts with batching

        Args:
            texts: List of input texts
            input_type: "passage" for documents, "query" for queries
            show_progress: Show progress bar

        Returns:
            List of embedding vectors
        """
        embeddings = []

        # Process in batches
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Generating embeddings ({input_type})")

        for i in iterator:
            batch = texts[i:i + self.batch_size]

            try:
                result = self.pc.inference.embed(
                    model=self.model,
                    inputs=batch,
                    parameters={"input_type": input_type}
                )

                # Extract embedding values from result
                batch_embeddings = [item['values'] for item in result]
                embeddings.extend(batch_embeddings)

                # Rate limiting - be gentle with API
                time.sleep(0.1)

            except Exception as e:
                print(f"Error embedding batch starting at index {i}: {e}")
                # Add zero vectors as fallback (will be filtered later)
                embeddings.extend([[0.0] * self.dimension] * len(batch))

        return embeddings

    def embed_chunks(self, chunks: List[Dict],
                    text_field: str = "text",
                    include_context: bool = True) -> List[List[float]]:
        """
        Generate embeddings for chunks

        Args:
            chunks: List of chunk dictionaries
            text_field: Field containing the text to embed
            include_context: Whether to include context in embedding

        Returns:
            List of embedding vectors
        """
        # Prepare texts for embedding
        texts = []
        for chunk in chunks:
            text = chunk.get(text_field, "")

            # Optionally include context for better embeddings
            if include_context and chunk.get("context"):
                # Combine context and text
                combined_text = f"{chunk['context']}\n\n{text}"
                texts.append(combined_text)
            else:
                texts.append(text)

        # Generate embeddings
        embeddings = self.embed_texts(texts, input_type="passage")

        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a search query

        Args:
            query: Search query text

        Returns:
            Query embedding vector
        """
        result = self.pc.inference.embed(
            model=self.model,
            inputs=[query],
            parameters={"input_type": "query"}
        )
        return result[0]['values']


# Keep VoyageEmbedder as an alias for backward compatibility
VoyageEmbedder = PineconeEmbedder


def main():
    """Example usage"""
    embedder = PineconeEmbedder()

    # Test with example texts
    texts = [
        "The company faces cybersecurity risks related to data breaches.",
        "Our dividend policy aims to return capital to shareholders.",
        "We comply with GDPR regulations in the European Union."
    ]

    print("Generating embeddings for example texts...")
    embeddings = embedder.embed_texts(texts)

    print(f"Generated {len(embeddings)} embeddings")
    print(f"Embedding dimension: {len(embeddings[0])}")

    # Test query embedding
    query = "What are the cybersecurity risks?"
    query_embedding = embedder.embed_query(query)
    print(f"Query embedding dimension: {len(query_embedding)}")

    # Calculate similarity
    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    similarities = [cosine_similarity(query_embedding, emb) for emb in embeddings]
    print(f"\nSimilarities to query: {similarities}")
    print(f"Most similar: {texts[np.argmax(similarities)]}")


if __name__ == "__main__":
    main()
