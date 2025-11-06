# query_single.py
from src.pipeline import SECFilingPipeline
import sys

def main():
    if len(sys.argv) < 2:
        print("Usage: python query_single.py 'Your question here'")
        sys.exit(1)

    question = sys.argv[1]

    # Initialize
    pipeline = SECFilingPipeline()
    query_engine = pipeline.initialize_query_engine()

    # Query
    print(f"\nQuestion: {question}\n")
    result = pipeline.query(question, use_metadata_filter=True)

    # Print answer
    print("Answer:")
    print(result['answer'])
    print("\n" + "="*80 + "\n")

    # Print citations
    print("Citations:")
    for cit in result['citations']:
        print(f"[{cit['number']}] {cit['ticker']} | {cit['filing_type']} | {cit['filing_date']}")

if __name__ == "__main__":
    main()