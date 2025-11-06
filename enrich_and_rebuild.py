"""
Enrich all chunks with metadata and rebuild Pinecone
"""
import sys
import json
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.processing.metadata_enrichment import MetadataEnricher
from src.pipeline import SECFilingPipeline


def main():
    print("="*80)
    print("ENRICHING CHUNKS AND REBUILDING PINECONE")
    print("="*80)
    
    # Load chunks
    chunks_file = Path("data/processed/all_chunks.json")
    print(f"\nLoading chunks from {chunks_file}...")
    with open(chunks_file) as f:
        chunks = json.load(f)
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Enrich chunks
    print("\nEnriching chunks with topic_category and disclosure_type...")
    print("Using Anthropic with prompt caching to reduce costs")
    enricher = MetadataEnricher()
    enriched_chunks = enricher.enrich_chunks_batch(chunks, batch_delay=0.5)
    
    # Save enriched chunks
    print(f"\nSaving enriched chunks...")
    with open(chunks_file, 'w') as f:
        json.dump(enriched_chunks, f, indent=2)
    print(f"✓ Saved to {chunks_file}")
    
    # Rebuild Pinecone
    print("\nRebuilding Pinecone vector database...")
    pipeline = SECFilingPipeline()
    
    # Clear existing data
    print("  Clearing existing Pinecone data...")
    pipeline.vector_store.delete_all()
    
    # Upload enriched chunks
    print("  Uploading enriched chunks...")
    result = pipeline.run_embedding_and_upload()
    
    print(f"\n✓ Uploaded {result['total_upserted']} chunks to Pinecone")
    
    # Initialize query engine
    print("\nInitializing query engine...")
    query_engine = pipeline.initialize_query_engine()
    print("✓ Query engine ready")
    
    # Test query
    print("\nTesting with a query...")
    test_result = pipeline.query(
        "What are the cybersecurity governance structures?",
        use_metadata_filter=True
    )
    print(f"✓ Test query successful")
    print(f"  Retrieved {len(test_result.get('citations', []))} chunks")
    
    print("\n" + "="*80)
    print("COMPLETE!")
    print("="*80)
    print("All chunks have been enriched and Pinecone has been rebuilt")
    print("Ready to run evaluation with metadata filtering")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
