"""
Hybrid retrieval combining BM25 (sparse) and dense retrieval with RRF
"""
import json
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
import anthropic
from collections import defaultdict

from config.config import (
    RETRIEVAL_CONFIG,
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    PROCESSED_DATA_DIR
)
from src.retrieval.embeddings import VoyageEmbedder
from src.retrieval.vector_store import PineconeVectorStore


class HybridRetriever:
    """
    Hybrid retrieval system combining:
    1. Metadata filtering
    2. BM25 sparse retrieval
    3. Dense retrieval with Voyage AI
    4. Reciprocal Rank Fusion
    """

    def __init__(self,
                 vector_store: PineconeVectorStore,
                 embedder: VoyageEmbedder,
                 anthropic_api_key: str = ANTHROPIC_API_KEY):
        """
        Initialize hybrid retriever

        Args:
            vector_store: Pinecone vector store
            embedder: Voyage AI embedder
            anthropic_api_key: Anthropic API key for query analysis
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key)

        # BM25 index (will be built from chunks)
        self.bm25 = None
        self.chunks = []
        self.chunk_id_to_idx = {}

        # Configuration
        self.top_k_sparse = RETRIEVAL_CONFIG["top_k_sparse"]
        self.top_k_dense = RETRIEVAL_CONFIG["top_k_dense"]
        self.top_k_final = RETRIEVAL_CONFIG["top_k_final"]
        self.rrf_k = RETRIEVAL_CONFIG["rrf_k"]

    def build_bm25_index(self, chunks: List[Dict]):
        """
        Build BM25 index from chunks

        Args:
            chunks: List of enriched chunk dictionaries
        """
        print(f"Building BM25 index from {len(chunks)} chunks...")

        self.chunks = chunks

        # Create mapping from chunk_id to index
        self.chunk_id_to_idx = {
            chunk.get("chunk_id", chunk.get("element_id", f"chunk_{i}")): i
            for i, chunk in enumerate(chunks)
        }

        # Tokenize texts for BM25
        tokenized_corpus = []
        for chunk in chunks:
            text = chunk.get("text", "")
            # Simple tokenization (could be improved with proper tokenizer)
            tokens = text.lower().split()
            tokenized_corpus.append(tokens)

        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"BM25 index built with {len(tokenized_corpus)} documents")

    def extract_query_metadata(self, query: str) -> Dict:
        """
        Extract structured metadata from query using Anthropic

        Extracts up to 5 topic_categories and 3 disclosure_types from query

        Args:
            query: User query

        Returns:
            Metadata dictionary for filtering with topic_category and disclosure_type lists
        """
        prompt = f"""Analyze this query and extract relevant metadata for filtering SEC filings.

Query: {query}

Select UP TO 5 relevant topic categories and UP TO 3 relevant disclosure types.

**Topic Categories (select up to 5):**
corporate_governance, risk_management, cybersecurity, data_privacy, financial_performance, capital_allocation, internal_controls, human_resources, supply_chain, human_rights, environmental_social, political_activities, legal_regulatory, technology_innovation, business_strategy, acquisitions_divestitures

**Disclosure Types (select up to 3):**
risk_factor, policy_description, governance_structure, financial_statement, management_discussion, legal_proceeding, control_assessment, forward_looking, historical_performance, regulatory_compliance, remediation_plan, incident_disclosure

Return ONLY a JSON object:
{{
  "topic_categories": ["topic1", "topic2", ...],
  "disclosure_types": ["type1", "type2", ...]
}}

If no relevant categories, return empty lists."""

        try:
            message = self.anthropic_client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )

            response_text = message.content[0].text.strip()

            # Parse JSON
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()

            metadata = json.loads(response_text)

            # Validate and limit
            valid_topics = [
                "corporate_governance", "risk_management", "cybersecurity", "data_privacy",
                "financial_performance", "capital_allocation", "internal_controls", "human_resources",
                "supply_chain", "human_rights", "environmental_social", "political_activities",
                "legal_regulatory", "technology_innovation", "business_strategy", "acquisitions_divestitures"
            ]
            valid_disclosures = [
                "risk_factor", "policy_description", "governance_structure", "financial_statement",
                "management_discussion", "legal_proceeding", "control_assessment", "forward_looking",
                "historical_performance", "regulatory_compliance", "remediation_plan", "incident_disclosure"
            ]

            # Clean and validate
            topics = [t for t in metadata.get("topic_categories", []) if t in valid_topics][:5]
            disclosures = [d for d in metadata.get("disclosure_types", []) if d in valid_disclosures][:3]

            result = {}
            if topics:
                result["topic_category"] = topics
            if disclosures:
                result["disclosure_type"] = disclosures

            return result

        except Exception as e:
            print(f"Error extracting query metadata: {e}")
            return {}

    def bm25_retrieve(self, query: str, top_k: int = None) -> List[Tuple[str, float]]:
        """
        Retrieve using BM25 sparse retrieval

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of (chunk_id, score) tuples
        """
        if self.bm25 is None:
            raise ValueError("BM25 index not built. Call build_bm25_index first.")

        if top_k is None:
            top_k = self.top_k_sparse

        # Tokenize query
        query_tokens = query.lower().split()

        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Convert to (chunk_id, score) tuples
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            chunk_id = chunk.get("chunk_id", chunk.get("element_id", f"chunk_{idx}"))
            results.append((chunk_id, float(scores[idx])))

        return results

    def dense_retrieve(self,
                      query: str,
                      top_k: int = None,
                      metadata_filter: Optional[Dict] = None,
                      min_results_threshold: int = 5) -> List[Tuple[str, float]]:
        """
        Retrieve using dense embeddings

        Args:
            query: Query text
            top_k: Number of results
            metadata_filter: Metadata filters for Pinecone
            min_results_threshold: Minimum number of results to accept with filtering.
                                  If fewer results, retry without filter.

        Returns:
            List of (chunk_id, score) tuples
        """
        if top_k is None:
            top_k = self.top_k_dense

        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)

        # Query vector store
        results = self.vector_store.query_with_text_filter(
            query_embedding=query_embedding,
            top_k=top_k,
            metadata_filters=metadata_filter
        )

        # If we used a metadata filter and got too few results, try again without the filter
        if metadata_filter and (results is None or len(results) < min_results_threshold):
            num_results = len(results) if results else 0
            print(f"Dense retrieval returned only {num_results} results with metadata filter "
                  f"(threshold: {min_results_threshold}); retrying without metadata filter")
            results = self.vector_store.query_with_text_filter(
                query_embedding=query_embedding,
                top_k=top_k,
                metadata_filters=None
            )

        # Convert to (chunk_id, score) tuples
        # The vector store returns matches with attributes 'id' and 'score'
        return [(getattr(match, 'id', match.get('id') if isinstance(match, dict) else None),
                 getattr(match, 'score', match.get('score') if isinstance(match, dict) else 0.0))
                for match in (results or [])]

    def reciprocal_rank_fusion(self,
                               rankings: List[List[Tuple[str, float]]],
                               k: int = None) -> List[Tuple[str, float]]:
        """
        Combine multiple rankings using Reciprocal Rank Fusion

        RRF score = sum(1 / (k + rank)) for each ranking

        Args:
            rankings: List of rankings (each is list of (chunk_id, score) tuples)
            k: RRF constant (default 60)

        Returns:
            Fused ranking as list of (chunk_id, score) tuples
        """
        if k is None:
            k = self.rrf_k

        rrf_scores = defaultdict(float)

        for ranking in rankings:
            for rank, (chunk_id, _) in enumerate(ranking):
                rrf_scores[chunk_id] += 1.0 / (k + rank + 1)

        # Sort by RRF score
        fused_ranking = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return fused_ranking

    def retrieve(self,
                query: str,
                use_metadata_filter: bool = True,
                top_k: int = None) -> List[Dict]:
        """
        Main retrieval method combining all strategies

        Pipeline:
        1. Extract metadata from query
        2. Retrieve with BM25 (sparse)
        3. Retrieve with dense embeddings (with optional metadata filtering)
        4. Fuse results with RRF
        5. Return top-k chunks

        Args:
            query: User query
            use_metadata_filter: Whether to use metadata filtering
            top_k: Number of final results (default from config)

        Returns:
            List of retrieved chunk dictionaries
        """
        if top_k is None:
            top_k = self.top_k_final

        # Step 1: Extract query metadata
        query_metadata = None
        if use_metadata_filter:
            print("Extracting query metadata...")
            query_metadata = self.extract_query_metadata(query)
            print(f"Query metadata: {json.dumps(query_metadata, indent=2)}")

        # Step 2: BM25 retrieval
        print(f"Retrieving with BM25 (top {self.top_k_sparse})...")
        bm25_results = self.bm25_retrieve(query, self.top_k_sparse)
        print(f"BM25 retrieved {len(bm25_results)} results")

        # Step 3: Dense retrieval
        print(f"Retrieving with dense embeddings (top {self.top_k_dense})...")
        dense_results = self.dense_retrieve(
            query,
            self.top_k_dense,
            metadata_filter=query_metadata if use_metadata_filter else None
        )
        print(f"Dense retrieval returned {len(dense_results)} results")

        # Step 4: Reciprocal Rank Fusion
        print("Fusing results with RRF...")
        fused_results = self.reciprocal_rank_fusion([bm25_results, dense_results])

        # Step 5: Get top-k chunks
        top_chunk_ids = [chunk_id for chunk_id, _ in fused_results[:top_k]]

        # Retrieve full chunk data
        retrieved_chunks = []
        for chunk_id in top_chunk_ids:
            if chunk_id in self.chunk_id_to_idx:
                idx = self.chunk_id_to_idx[chunk_id]
                retrieved_chunks.append(self.chunks[idx])

        print(f"Final retrieved chunks: {len(retrieved_chunks)}")

        return retrieved_chunks

    def get_surrounding_chunks(self, chunk: Dict, num_before: int = 1,
                             num_after: int = 1) -> List[Dict]:
        """
        Get surrounding chunks for context

        Args:
            chunk: Target chunk
            num_before: Number of chunks before
            num_after: Number of chunks after

        Returns:
            List of surrounding chunks (including target)
        """
        chunk_index = chunk["metadata"].get("chunk_index")
        accession_number = chunk["metadata"].get("accession_number")

        if chunk_index is None or accession_number is None:
            return [chunk]

        # Find chunks from same filing
        same_filing_chunks = [
            c for c in self.chunks
            if c["metadata"].get("accession_number") == accession_number
        ]

        # Sort by chunk index
        same_filing_chunks.sort(key=lambda x: x["metadata"].get("chunk_index", 0))

        # Find target chunk position
        target_idx = None
        for idx, c in enumerate(same_filing_chunks):
            if c["metadata"].get("chunk_index") == chunk_index:
                target_idx = idx
                break

        if target_idx is None:
            return [chunk]

        # Get surrounding chunks
        start_idx = max(0, target_idx - num_before)
        end_idx = min(len(same_filing_chunks), target_idx + num_after + 1)

        return same_filing_chunks[start_idx:end_idx]

    def retrieve_with_context(self,
                             query: str,
                             use_metadata_filter: bool = True,
                             top_k: int = None,
                             surrounding_chunks: int = None) -> List[List[Dict]]:
        """
        Retrieve chunks with surrounding context

        Args:
            query: User query
            use_metadata_filter: Whether to use metadata filtering
            top_k: Number of results
            surrounding_chunks: Number of chunks before/after to include

        Returns:
            List of chunk groups (each group is a list with target + surrounding chunks)
        """
        if surrounding_chunks is None:
            surrounding_chunks = RETRIEVAL_CONFIG["surrounding_chunks"]

        # Get initial results
        retrieved_chunks = self.retrieve(query, use_metadata_filter, top_k)

        # Get surrounding chunks for each
        results_with_context = []
        for chunk in retrieved_chunks:
            chunk_group = self.get_surrounding_chunks(
                chunk,
                num_before=surrounding_chunks,
                num_after=surrounding_chunks
            )
            results_with_context.append(chunk_group)

        return results_with_context


def main():
    """Example usage"""
    # This would typically be called after chunks are uploaded to Pinecone
    pass


if __name__ == "__main__":
    main()
