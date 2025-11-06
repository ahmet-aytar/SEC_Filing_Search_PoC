"""
Complete pipeline orchestrator for SEC filing analysis system
"""
import json
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

from config.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.ingestion.sec_edgar_client import SECEdgarClient
from src.processing.document_processor import DocumentProcessor
from src.processing.chunking import SemanticChunker
from src.retrieval.embeddings import VoyageEmbedder
from src.retrieval.vector_store import PineconeVectorStore
from src.retrieval.hybrid_retrieval import HybridRetriever
from src.retrieval.query_engine import QueryEngine


class SECFilingPipeline:
    """
    Complete pipeline for SEC filing ingestion, processing, and querying
    """

    def __init__(self):
        """Initialize all pipeline components"""
        print("Initializing SEC Filing Analysis Pipeline...")

        # Ingestion
        self.sec_edgar_client = SECEdgarClient()

        # Processing
        self.document_processor = DocumentProcessor()
        self.chunker = SemanticChunker()

        # Retrieval
        self.embedder = VoyageEmbedder()
        self.vector_store = PineconeVectorStore()

        # Query engine (initialized after BM25 index is built)
        self.retriever = None
        self.query_engine = None

        print("Pipeline initialized!")

    def run_ingestion(self,
                     tickers: List[str],
                     filing_types: Optional[List[str]] = None,
                     start_date: Optional[str] = None,
                     end_date: Optional[str] = None,
                     max_filings_per_company: int = 3) -> List[Dict]:
        """
        Step 1: Ingest SEC filings from SEC Edgar

        Args:
            tickers: List of stock tickers
            filing_types: Types of filings to download
            start_date: Start date for filings
            max_filings_per_company: Maximum filings per company

        Returns:
            List of downloaded filing metadata
        """
        print("\n" + "="*80)
        print("STEP 1: INGESTING SEC FILINGS")
        print("="*80)

        filings = self.sec_edgar_client.bulk_download_filings(
            tickers=tickers,
            filing_types=filing_types,
            start_date=start_date,
            end_date=end_date,
            max_filings_per_company=max_filings_per_company
        )

        return filings

    def run_document_processing(self) -> Dict[str, List[Dict]]:
        """
        Step 2: Process documents with Unstructured.io

        Returns:
            Dictionary of processed elements
        """
        print("\n" + "="*80)
        print("STEP 2: PROCESSING DOCUMENTS WITH UNSTRUCTURED.IO")
        print("="*80)

        processed_elements = self.document_processor.process_multiple_filings()

        return processed_elements

    def run_chunking(self) -> Dict[str, List[Dict]]:
        """
        Step 3: Create chunks using recursive chunking

        Returns:
            Dictionary of chunks
        """
        print("\n" + "="*80)
        print("STEP 3: RECURSIVE CHUNKING")
        print("="*80)

        chunks = self.chunker.process_multiple_filings()

        return chunks

    def prepare_chunks_for_upload(self, max_filings: Optional[int] = None) -> Dict[str, List[Dict]]:
        """
        Step 4: Prepare chunks for upload (no enrichment - using original metadata only)

        Args:
            max_filings: Maximum number of filings to prepare (for testing)

        Returns:
            Dictionary of chunks ready for upload
        """
        print("\n" + "="*80)
        print("STEP 4: PREPARING CHUNKS FOR UPLOAD (NO ENRICHMENT)")
        print("="*80)

        # Get list of chunk files
        chunk_files = list(PROCESSED_DATA_DIR.glob("*_chunks.json"))

        if max_filings:
            chunk_files = chunk_files[:max_filings]
            print(f"Limiting to {max_filings} filings")

        all_chunks = {}

        for chunk_file in chunk_files:
            accession_number = chunk_file.stem.replace("_chunks", "")
            with open(chunk_file, 'r') as f:
                chunks = json.load(f)
                all_chunks[accession_number] = chunks
                print(f"Loaded {len(chunks)} chunks from {accession_number}")

        return all_chunks

    def run_embedding_and_upload(self) -> Dict:
        """
        Step 5: Generate embeddings and upload to Pinecone

        Returns:
            Summary of upload operation
        """
        print("\n" + "="*80)
        print("STEP 5: GENERATING EMBEDDINGS AND UPLOADING TO PINECONE")
        print("="*80)

        # Load all chunks (no enrichment files - using original chunks)
        chunk_files = list(PROCESSED_DATA_DIR.glob("*_chunks.json"))

        if not chunk_files:
            raise ValueError("No chunk files found. Run chunking first.")

        all_chunks = []
        for chunk_file in chunk_files:
            with open(chunk_file, 'r') as f:
                chunks = json.load(f)
                all_chunks.extend(chunks)

        print(f"Loaded {len(all_chunks)} chunks")

        # Generate embeddings (no context since we're not enriching)
        print("Generating embeddings with Pinecone llama-text-embed-v2...")
        embeddings = self.embedder.embed_chunks(
            chunks=all_chunks,
            include_context=False
        )

        # Upload to Pinecone
        print("Uploading to Pinecone...")
        result = self.vector_store.upsert_chunks(
            chunks=all_chunks,
            embeddings=embeddings
        )

        # Save all chunks for BM25 index
        chunks_path = PROCESSED_DATA_DIR / "all_chunks.json"
        with open(chunks_path, 'w') as f:
            json.dump(all_chunks, f, indent=2)

        print(f"Saved all chunks to {chunks_path}")

        return result

    def initialize_query_engine(self):
        """
        Step 6: Initialize query engine with BM25 and hybrid retrieval

        Returns:
            QueryEngine instance
        """
        print("\n" + "="*80)
        print("STEP 6: INITIALIZING QUERY ENGINE")
        print("="*80)

        # Load all chunks
        chunks_path = PROCESSED_DATA_DIR / "all_chunks.json"

        if not chunks_path.exists():
            raise ValueError("All chunks file not found. Run embedding_and_upload first.")

        with open(chunks_path, 'r') as f:
            all_chunks = json.load(f)

        print(f"Loaded {len(all_chunks)} chunks")

        # Initialize hybrid retriever
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder
        )

        # Build BM25 index
        print("Building BM25 index...")
        self.retriever.build_bm25_index(all_chunks)

        # Initialize query engine
        self.query_engine = QueryEngine(retriever=self.retriever)

        print("Query engine ready!")

        return self.query_engine

    def run_full_pipeline(self,
                         tickers: List[str],
                         filing_types: Optional[List[str]] = None,
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None,
                         max_filings_per_company: int = 3):
        """
        Run the complete pipeline from ingestion to query engine setup
        (No enrichment - using original metadata only)

        Args:
            tickers: List of stock tickers
            filing_types: Types of filings to download
            start_date: Start date for filings
            max_filings_per_company: Maximum filings per company
        """
        print("\n" + "="*80)
        print("RUNNING FULL SEC FILING ANALYSIS PIPELINE")
        print("="*80)

        # Step 1: Ingestion
        filings = self.run_ingestion(
            tickers=tickers,
            filing_types=filing_types,
            start_date=start_date,
            end_date=end_date,
            max_filings_per_company=max_filings_per_company
        )

        # Step 2: Document Processing
        processed = self.run_document_processing()

        # Step 3: Chunking
        chunks = self.run_chunking()

        # Step 4: Prepare chunks (no enrichment)
        prepared = self.prepare_chunks_for_upload()

        # Step 5: Embedding and Upload
        upload_result = self.run_embedding_and_upload()

        # Step 6: Initialize Query Engine
        query_engine = self.initialize_query_engine()

        print("\n" + "="*80)
        print("PIPELINE COMPLETE!")
        print("="*80)
        print(f"Total filings processed: {len(filings)}")
        print(f"Total chunks created: {upload_result['total_upserted']}")
        print("Query engine ready for use")

        return query_engine

    def query(self, query: str, use_metadata_filter: bool = True) -> Dict:
        """
        Query the system

        Args:
            query: User query
            use_metadata_filter: Whether to use metadata filtering

        Returns:
            Query results with answer and citations
        """
        if self.query_engine is None:
            raise ValueError("Query engine not initialized. Run initialize_query_engine first.")

        return self.query_engine.query(
            query=query,
            use_metadata_filter=use_metadata_filter
        )


def main():
    """Example usage of the full pipeline"""
    # Initialize pipeline
    pipeline = SECFilingPipeline()

    # Example: Run full pipeline with a small dataset
    tickers = ["AAPL", "MSFT"]  # Start with 2 companies for testing
    filing_types = ["10-K"]  # Just annual reports
    start_date = "2023-01-01"

    # Run pipeline (no enrichment - using original metadata only)
    query_engine = pipeline.run_full_pipeline(
        tickers=tickers,
        filing_types=filing_types,
        start_date=start_date,
        max_filings_per_company=1  # Just 1 filing per company
    )

    # Test queries
    test_queries = [
        "Extract paragraphs about cybersecurity governance or incident response plans",
        "Find where companies mention AI ethics or responsible AI in filings"
    ]

    for query in test_queries:
        result = pipeline.query(query)
        print(query_engine.format_output(result))


if __name__ == "__main__":
    main()
