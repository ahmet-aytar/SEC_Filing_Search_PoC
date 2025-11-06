"""
Pinecone vector store for storing and retrieving enriched chunks
"""
import json
from typing import List, Dict, Optional, Any
from pathlib import Path
import numpy as np
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm
import time

from config.config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    EMBEDDING_CONFIG,
    PROCESSED_DATA_DIR
)


class PineconeVectorStore:
    """
    Manage Pinecone vector database for SEC filing chunks
    """

    def __init__(self,
                 api_key: str = PINECONE_API_KEY,
                 index_name: str = PINECONE_INDEX_NAME,
                 namespace: str = PINECONE_NAMESPACE):
        """
        Initialize Pinecone vector store

        Args:
            api_key: Pinecone API key
            index_name: Name of the Pinecone index
            namespace: Namespace for organizing vectors
        """
        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.namespace = namespace
        self.dimension = EMBEDDING_CONFIG["dimension"]

        # Initialize or connect to index
        self._initialize_index()

    def _initialize_index(self):
        """Create index if it doesn't exist, or connect to existing index"""
        existing_indexes = [index.name for index in self.pc.list_indexes()]

        if self.index_name not in existing_indexes:
            print(f"Creating new index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            # Wait for index to be ready
            time.sleep(10)

        self.index = self.pc.Index(self.index_name)
        print(f"Connected to index: {self.index_name}")

    def _prepare_metadata(self, chunk: Dict) -> Dict[str, Any]:
        """
        Prepare metadata for Pinecone storage

        Only includes original metadata from DataMule and Unstructured.io
        No additional enrichment metadata (topics, geography, etc.)

        Pinecone metadata requirements:
        - Only certain types allowed (string, number, boolean, list of strings)
        - Lists must contain only strings
        - No nested objects

        Args:
            chunk: Chunk dictionary with original metadata

        Returns:
            Flattened metadata dictionary
        """
        metadata = chunk.get("metadata", {})

        # Prepare flat metadata structure with useful filtering fields
        pinecone_metadata = {
            # Company information (from DataMule)
            "company_name": str(metadata.get("company_name", "Unknown")),
            "ticker": str(metadata.get("ticker", "Unknown")),
            "cik": str(metadata.get("cik", "Unknown")),

            # Filing information (from DataMule)
            "filing_type": str(metadata.get("filing_type", "Unknown")),
            "filing_date": str(metadata.get("filing_date", "Unknown")),
            "accession_number": str(metadata.get("accession_number", "Unknown")),

            # Section information (from Unstructured.io)
            "section_name": str(metadata.get("section_name", "Unknown")),
            "section_type": str(metadata.get("section_type", "other")),

            # Element information (from Unstructured.io)
            "element_type": str(metadata.get("element_type", "paragraph")),
            "page_number": int(metadata.get("page_number", 0)) if metadata.get("page_number") else 0,

            # Enriched metadata (from Anthropic)
            "topic_category": str(metadata.get("topic_category", "business_strategy")),
            "disclosure_type": str(metadata.get("disclosure_type", "management_discussion")),

            # Chunk information (for retrieval)
            "chunk_index": int(metadata.get("chunk_index", 0)),
            "total_chunks": int(metadata.get("total_chunks", 0)),
            "token_count": int(metadata.get("token_count", 0)),

            # Original text for citation
            "text": str(chunk.get("text", ""))[:1000],  # Limit text length in metadata

            # Source filename (helps citations)
            "filename": str(metadata.get("filename", metadata.get("source_file", "")))
        }

        return pinecone_metadata

    def upsert_chunks(self, chunks: List[Dict], embeddings: List[List[float]],
                     batch_size: int = 100) -> Dict:
        """
        Upload chunks and their embeddings to Pinecone

        Args:
            chunks: List of enriched chunk dictionaries
            embeddings: List of embedding vectors
            batch_size: Number of vectors to upsert per batch

        Returns:
            Summary of upsert operation
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        vectors_to_upsert = []
        skipped_zero_embeddings = 0

        for chunk, embedding in zip(chunks, embeddings):
            # Skip zero embeddings (Pinecone rejects them)
            if all(v == 0.0 for v in embedding):
                skipped_zero_embeddings += 1
                print(f"Skipping chunk {chunk.get('chunk_id', 'unknown')} with all-zero embedding")
                continue

            chunk_id = chunk.get("chunk_id", chunk.get("element_id", ""))
            metadata = self._prepare_metadata(chunk)

            vector = {
                "id": chunk_id,
                "values": embedding,
                "metadata": metadata
            }

            vectors_to_upsert.append(vector)

        if skipped_zero_embeddings > 0:
            print(f"Skipped {skipped_zero_embeddings} chunks with zero embeddings")

        # Upsert in batches
        total_upserted = 0
        for i in tqdm(range(0, len(vectors_to_upsert), batch_size),
                     desc="Upserting to Pinecone"):
            batch = vectors_to_upsert[i:i + batch_size]
            self.index.upsert(
                vectors=batch,
                namespace=self.namespace
            )
            total_upserted += len(batch)

        print(f"Upserted {total_upserted} vectors to Pinecone")

        return {
            "total_upserted": total_upserted,
            "namespace": self.namespace,
            "index_name": self.index_name
        }

    def query(self,
             query_embedding: List[float],
             top_k: int = 10,
             filter_dict: Optional[Dict] = None,
             include_metadata: bool = True) -> List[Dict]:
        """
        Query the vector store

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_dict: Metadata filter dictionary
            include_metadata: Whether to include metadata in results

        Returns:
            List of matching chunks with scores
        """
        results = self.index.query(
            namespace=self.namespace,
            vector=query_embedding,
            top_k=top_k,
            filter=filter_dict,
            include_metadata=include_metadata
        )

        return results.matches

    def query_with_text_filter(self,
                              query_embedding: List[float],
                              top_k: int = 10,
                              metadata_filters: Optional[Dict] = None) -> List[Dict]:
        """
        Query with metadata filtering

        Args:
            query_embedding: Query vector
            top_k: Number of results
            metadata_filters: Dictionary of metadata filters
                Example: {
                    "topics": ["cybersecurity"],
                    "filing_type": "10-K",
                    "has_financial_data": True
                }

        Returns:
            List of matching results
        """
        # Build Pinecone filter
        pinecone_filter = self._build_pinecone_filter(metadata_filters)

        return self.query(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_dict=pinecone_filter,
            include_metadata=True
        )

    def _build_pinecone_filter(self, metadata_filters: Optional[Dict]) -> Optional[Dict]:
        """
        Build Pinecone filter from metadata dictionary

        Args:
            metadata_filters: Metadata filter dictionary

        Returns:
            Pinecone filter format
        """
        if not metadata_filters:
            return None

        filter_conditions = []

        for key, value in metadata_filters.items():
            if value is None or value == "" or value == []:
                continue

            if isinstance(value, list):
                # For list fields, use $in operator
                filter_conditions.append({key: {"$in": value}})
            elif isinstance(value, bool):
                # For boolean fields
                filter_conditions.append({key: {"$eq": value}})
            else:
                # For string/number fields
                filter_conditions.append({key: {"$eq": value}})

        if not filter_conditions:
            return None

        # Combine with AND
        if len(filter_conditions) == 1:
            return filter_conditions[0]
        else:
            return {"$and": filter_conditions}

    def get_stats(self) -> Dict:
        """Get index statistics"""
        stats = self.index.describe_index_stats()
        return {
            "total_vectors": stats.total_vector_count,
            "dimension": stats.dimension,
            "namespaces": stats.namespaces
        }

    def delete_all(self, namespace: Optional[str] = None):
        """Delete all vectors in a namespace"""
        ns = namespace or self.namespace
        self.index.delete(delete_all=True, namespace=ns)
        print(f"Deleted all vectors in namespace: {ns}")


def main():
    """Example usage"""
    # Initialize vector store
    vector_store = PineconeVectorStore()

    # Get stats
    stats = vector_store.get_stats()
    print(f"Vector store stats: {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()
