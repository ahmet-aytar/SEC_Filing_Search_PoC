"""
Configuration file for SEC filing analysis system
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Create directories if they don't exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# API Keys
DATAMULE_API_KEY = os.getenv("DATAMULE_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
UNSTRUCTURED_API_KEY = os.getenv("UNSTRUCTURED_API_KEY")

# Pinecone Configuration
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "us-west1-gcp")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "sec-filings-index")
PINECONE_NAMESPACE = "sec-filings-v1"
PINECONE_EMBEDDING_MODEL = os.getenv("PINECONE_EMBEDDING_MODEL", "llama-text-embed-v2")

# SEC Filing Types (relevant for our queries)
SEC_FILING_TYPES = [
    "10-K",   # Annual report - comprehensive company info
    "10-Q",   # Quarterly report
    "8-K",    # Current report for major events
    "DEF 14A", # Proxy statement - governance and compensation
    "20-F",   # Annual report for foreign issuers
]

# Chunking Configuration
CHUNKING_CONFIG = {
    "chunk_size": 1024,  # tokens
    "chunk_overlap": 100,  # tokens
    "min_chunk_size": 512,
    "separators": ["\n\n", "\n", ". ", " ", ""],
}

# Embedding Configuration
EMBEDDING_CONFIG = {
    "model": "llama-text-embed-v2",  # Pinecone embedding model
    "dimension": 4096,  # Llama Text Embed v2 dimension
    "batch_size": 32,
}

# Retrieval Configuration
RETRIEVAL_CONFIG = {
    "top_k_sparse": 50,  # BM25 results
    "top_k_dense": 50,   # Dense retrieval results
    "top_k_final": 10,   # After RRF fusion
    "surrounding_chunks": 1,  # Number of chunks before/after to include
    "rrf_k": 60,  # RRF constant
}

# Anthropic Configuration
ANTHROPIC_MODEL = "claude-sonnet-4-5-20250929"
ANTHROPIC_MAX_TOKENS = 4096

# Note: Query metadata extraction is handled inline in hybrid_retrieval.py
# This is kept for reference but not actively used

# Output Generation Prompt
OUTPUT_GENERATION_PROMPT = """You are an expert financial analyst reviewing SEC filings. Based on the retrieved document chunks below, provide a comprehensive answer to the user's query.

Query: {query}

Retrieved Chunks with Citations:
{chunks_with_citations}

Instructions:
1. Synthesize information from the chunks to directly answer the query
2. Use inline citations [1], [2], etc. referring to the chunk numbers
3. Organize your response with clear sections if multiple aspects are covered
4. Highlight key findings, metrics, or specific language used
5. Note any patterns or commonalities across different filings
6. Be specific about which companies and filings contain the information

Format your response clearly and professionally."""

# Metadata Schema for Pinecone
METADATA_SCHEMA = {
    # Original metadata from DataMule & Unstructured.io
    "company_name": "string",
    "ticker": "string",
    "cik": "string",
    "filing_type": "string",
    "filing_date": "string",
    "accession_number": "string",
    "section_name": "string",
    "section_type": "string",
    "element_type": "string",  # from unstructured: NarrativeText, Table, ListItem, etc.
    "page_number": "int",

    # Chunk-specific metadata
    "chunk_index": "int",
    "total_chunks": "int",
    "token_count": "int",

    # AI-enriched metadata (from Anthropic)
    "topic_category": "string",  # Single value from 16 categories
    "disclosure_type": "string",  # Single value from 12 types
}
