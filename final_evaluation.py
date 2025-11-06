"""
Final Evaluation: Run RAGAS with and without metadata filtering
Shows comparison of both approaches with simplified citations
"""
import sys
import json
from pathlib import Path
from datetime import datetime
import time

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.pipeline import SECFilingPipeline
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset


def print_section(title, char="="):
    """Print formatted section header"""
    print("\n" + char*80)
    print(title)
    print(char*80 + "\n")


def evaluate_with_ragas(query, answer, contexts):
    """Evaluate with RAGAS metrics"""
    try:
        data = {
            "question": [query],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truths": [[answer]],
            "reference": [answer]
        }
        
        dataset = Dataset.from_dict(data)
        result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
        
        return {
            "faithfulness": float(result['faithfulness']),
            "answer_relevancy": float(result['answer_relevancy']),
            "context_precision": float(result['context_precision']),
            "context_recall": float(result['context_recall'])
        }
    except Exception as e:
        print(f"  ⚠ RAGAS error: {e}")
        return {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "context_recall": None, "error": str(e)}


def main():
    """Run evaluation with and without metadata filtering"""
    
    start_time = datetime.now()
    
    print_section("FINAL EVALUATION - WITH AND WITHOUT METADATA FILTERING")
    print(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Initialize
    print("Initializing pipeline...")
    pipeline = SECFilingPipeline()
    query_engine = pipeline.initialize_query_engine()
    print("✓ Pipeline ready\n")
    
    # Test queries
    test_queries = [
        "Extract paragraphs about cybersecurity governance or incident response plans",
        "Sections describing dividend policy changes or capital allocation strategy",
        "Disclosures referencing human-rights due diligence in supply chains",
        "Descriptions of material weakness remediation in internal controls",
        "Find where companies mention AI ethics or responsible AI in filings",
        "Examples of data-privacy risk language referencing GDPR or CCPA"
    ]
    
    print(f"Evaluating {len(test_queries)} queries\n")
    
    results_with = []
    results_without = []
    
    # Process each query
    for i, query in enumerate(test_queries, 1):
        print_section(f"QUERY {i}/{len(test_queries)}", char="─")
        print(f"Question: {query}\n")
        
        # WITH metadata filtering
        print("[WITH METADATA FILTERING]")
        start = time.time()
        result_with = pipeline.query(query, use_metadata_filter=True)
        time_with = time.time() - start
        
        answer_with = result_with.get('answer', '')
        citations_with = result_with.get('citations', [])
        contexts_with = [c.get('text', '') for c in citations_with]
        
        print(f"✓ Query completed in {time_with:.2f}s")
        print(f"  Retrieved {len(citations_with)} chunks")
        print("  Citations:")
        for cit in citations_with[:3]:  # Show first 3
            print(f"    - {cit.get('ticker')} | {cit.get('filing_type')} | {cit.get('filing_date')}")
        
        # WITHOUT metadata filtering
        print("\n[WITHOUT METADATA FILTERING]")
        start = time.time()
        result_without = pipeline.query(query, use_metadata_filter=False)
        time_without = time.time() - start
        
        answer_without = result_without.get('answer', '')
        citations_without = result_without.get('citations', [])
        contexts_without = [c.get('text', '') for c in citations_without]
        
        print(f"✓ Query completed in {time_without:.2f}s")
        print(f"  Retrieved {len(citations_without)} chunks")
        print("  Citations:")
        for cit in citations_without[:3]:  # Show first 3
            print(f"    - {cit.get('ticker')} | {cit.get('filing_type')} | {cit.get('filing_date')}")
        
        # RAGAS evaluation for WITH filtering
        print("\n[RAGAS METRICS - WITH FILTERING]")
        metrics_with = evaluate_with_ragas(query, answer_with, contexts_with)
        if not metrics_with.get('error'):
            print(f"  Faithfulness:      {metrics_with['faithfulness']:.4f}")
            print(f"  Answer Relevancy:  {metrics_with['answer_relevancy']:.4f}")
            print(f"  Context Precision: {metrics_with['context_precision']:.4f}")
            print(f"  Context Recall:    {metrics_with['context_recall']:.4f}")
        
        # RAGAS evaluation for WITHOUT filtering
        print("\n[RAGAS METRICS - WITHOUT FILTERING]")
        metrics_without = evaluate_with_ragas(query, answer_without, contexts_without)
        if not metrics_without.get('error'):
            print(f"  Faithfulness:      {metrics_without['faithfulness']:.4f}")
            print(f"  Answer Relevancy:  {metrics_without['answer_relevancy']:.4f}")
            print(f"  Context Precision: {metrics_without['context_precision']:.4f}")
            print(f"  Context Recall:    {metrics_without['context_recall']:.4f}")
        
        # Store results
        results_with.append({
            "query": query,
            "answer": answer_with,
            "num_chunks": len(citations_with),
            "query_time": time_with,
            "metrics": metrics_with,
            "citations": [{"ticker": c.get('ticker'), "filing_type": c.get('filing_type'), "filing_date": c.get('filing_date')} for c in citations_with]
        })
        
        results_without.append({
            "query": query,
            "answer": answer_without,
            "num_chunks": len(citations_without),
            "query_time": time_without,
            "metrics": metrics_without,
            "citations": [{"ticker": c.get('ticker'), "filing_type": c.get('filing_type'), "filing_date": c.get('filing_date')} for c in citations_without]
        })
    
    # Calculate averages
    print_section("COMPARISON SUMMARY")
    
    valid_with = [r['metrics'] for r in results_with if not r['metrics'].get('error')]
    valid_without = [r['metrics'] for r in results_without if not r['metrics'].get('error')]
    
    print("Average RAGAS Metrics:\n")
    print(f"{'Metric':<25} {'With Filter':<15} {'Without Filter':<15} {'Difference':<15}")
    print("─"*70)
    
    for metric in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']:
        vals_with = [m[metric] for m in valid_with if m.get(metric) is not None]
        vals_without = [m[metric] for m in valid_without if m.get(metric) is not None]
        
        avg_with = sum(vals_with) / len(vals_with) if vals_with else 0
        avg_without = sum(vals_without) / len(vals_without) if vals_without else 0
        diff = avg_with - avg_without
        
        print(f"{metric.replace('_', ' ').title():<25} {avg_with:<15.4f} {avg_without:<15.4f} {diff:>+.4f}")
    
    # Save results
    output_file = Path("data/evaluation/final_comparison_2.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump({
            "timestamp": start_time.isoformat(),
            "with_metadata_filtering": results_with,
            "without_metadata_filtering": results_without
        }, f, indent=2)
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print_section("COMPLETE")
    print(f"Duration: {duration:.1f}s ({duration/60:.1f} minutes)")
    print(f"Results saved to: {output_file}")
    print(f"Full log saved to: final_evaluation.log")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
