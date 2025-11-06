"""
Complete query engine with citation generation
"""
import json
from typing import List, Dict, Optional
import anthropic

from config.config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    ANTHROPIC_MAX_TOKENS,
    OUTPUT_GENERATION_PROMPT
)
from src.retrieval.hybrid_retrieval import HybridRetriever


class QueryEngine:
    """
    End-to-end query engine for SEC filing analysis
    """

    def __init__(self,
                 retriever: HybridRetriever,
                 anthropic_api_key: str = ANTHROPIC_API_KEY):
        """
        Initialize query engine

        Args:
            retriever: Hybrid retriever instance
            anthropic_api_key: Anthropic API key
        """
        self.retriever = retriever
        self.anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key)

    def format_chunks_with_citations(self,
                                    chunk_groups: List[List[Dict]]) -> str:
        """
        Format retrieved chunks with citation numbers

        Args:
            chunk_groups: List of chunk groups (with surrounding context)

        Returns:
            Formatted string with chunks and citations
        """
        formatted_chunks = []

        for idx, chunk_group in enumerate(chunk_groups, 1):
            # Main chunk is typically in the middle of the group
            main_chunk = chunk_group[len(chunk_group) // 2]

            # Combine all chunks in the group
            combined_text = "\n\n".join([c.get("text", "") for c in chunk_group])

            metadata = main_chunk["metadata"]

            citation_info = f"""
[{idx}] {metadata.get('company_name', 'Unknown')} - {metadata.get('filing_type', 'Unknown')} ({metadata.get('filing_date', 'Unknown')})
Section: {metadata.get('section_name', 'Unknown')}
Context: {main_chunk.get('context', 'No context available')}

{combined_text}
{'=' * 80}
"""
            formatted_chunks.append(citation_info)

        return "\n".join(formatted_chunks)

    def generate_answer(self,
                       query: str,
                       retrieved_chunks: List[List[Dict]]) -> Dict:
        """
        Generate answer using LLM with retrieved chunks

        Args:
            query: User query
            retrieved_chunks: List of chunk groups with context

        Returns:
            Dictionary with answer and metadata
        """
        # Format chunks with citations
        chunks_text = self.format_chunks_with_citations(retrieved_chunks)

        # Create prompt
        prompt = OUTPUT_GENERATION_PROMPT.format(
            query=query,
            chunks_with_citations=chunks_text
        )

        # Generate answer
        message = self.anthropic_client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=ANTHROPIC_MAX_TOKENS,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        answer = message.content[0].text

        return {
            "query": query,
            "answer": answer,
            "num_chunks_retrieved": len(retrieved_chunks),
            "citations": self._extract_citations(retrieved_chunks)
        }

    def _extract_citations(self, chunk_groups: List[List[Dict]]) -> List[Dict]:
        """
        Extract citation metadata

        Args:
            chunk_groups: Retrieved chunk groups

        Returns:
            List of citation dictionaries
        """
        citations = []

        for idx, chunk_group in enumerate(chunk_groups, 1):
            main_chunk = chunk_group[len(chunk_group) // 2]
            metadata = main_chunk["metadata"]

            citation = {
                "number": idx,
                "company_name": metadata.get("company_name"),
                "ticker": metadata.get("ticker"),
                "filing_type": metadata.get("filing_type"),
                "filing_date": metadata.get("filing_date"),
                "accession_number": metadata.get("accession_number"),
                "filename": metadata.get("filename"),
                "section": metadata.get("section_name"),
                "page_number": metadata.get("page_number"),
                "context": main_chunk.get("context", ""),
                "text_preview": main_chunk.get("text", "")[:200] + "..."
            }

            citations.append(citation)

        return citations

    def query(self,
             query: str,
             use_metadata_filter: bool = True,
             top_k: int = None,
             include_surrounding: bool = True) -> Dict:
        """
        Main query method

        Args:
            query: User query
            use_metadata_filter: Whether to use metadata filtering
            top_k: Number of chunks to retrieve
            include_surrounding: Whether to include surrounding chunks

        Returns:
            Dictionary with answer and citations
        """
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print(f"{'='*80}\n")

        # Retrieve relevant chunks
        if include_surrounding:
            retrieved_chunks = self.retriever.retrieve_with_context(
                query=query,
                use_metadata_filter=use_metadata_filter,
                top_k=top_k
            )
        else:
            chunks = self.retriever.retrieve(
                query=query,
                use_metadata_filter=use_metadata_filter,
                top_k=top_k
            )
            # Wrap each chunk in a list
            retrieved_chunks = [[chunk] for chunk in chunks]

        if not retrieved_chunks:
            return {
                "query": query,
                "answer": "No relevant information found in the indexed filings.",
                "num_chunks_retrieved": 0,
                "citations": []
            }

        # Generate answer
        print("Generating answer...")
        result = self.generate_answer(query, retrieved_chunks)

        print(f"\n{'='*80}")
        print("Answer:")
        print(result["answer"])
        print(f"\n{len(result['citations'])} citations")
        print(f"{'='*80}\n")

        return result

    def format_output(self, result: Dict) -> str:
        """
        Format query result for display

        Args:
            result: Result dictionary from query method

        Returns:
            Formatted string
        """
        output = f"""
{'='*80}
QUERY: {result['query']}
{'='*80}

ANSWER:
{result['answer']}

{'='*80}
CITATIONS ({len(result['citations'])}):
{'='*80}
"""

        for citation in result["citations"]:
            output += f"""
[{citation['number']}] Ticker: {citation['ticker']} | Filing: {citation['filing_type']} | Date: {citation['filing_date']}
---
"""

        return output


def main():
    """Example usage - would be called after full pipeline is set up"""
    pass


if __name__ == "__main__":
    main()
