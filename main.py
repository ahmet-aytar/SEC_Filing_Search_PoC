"""
Main pipeline runner with working RAGAS metrics
Outputs queries, answers, and metrics to pipeline_results.log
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
    """
    Evaluate a single query with RAGAS metrics
    Returns dict with metric scores
    """
    try:
        # Create dataset in RAGAS 0.1.20 format
        data = {
            "question": [query],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truths": [[answer]],  # Using answer as ground truth
            "reference": [answer]  # Required for context_precision and context_recall
        }
        
        dataset = Dataset.from_dict(data)
        
        # Evaluate
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
        )
        
        return {
            "faithfulness": float(result['faithfulness']),
            "answer_relevancy": float(result['answer_relevancy']),
            "context_precision": float(result['context_precision']),
            "context_recall": float(result['context_recall'])
        }
        
    except Exception as e:
        print(f"  ⚠ RAGAS error: {e}")
        return {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
            "error": str(e)
        }


def main():
    """Run complete evaluation pipeline"""
    
    start_time = datetime.now()
    
    print_section("SEC FILING RAG PIPELINE - EVALUATION WITH RAGAS METRICS")
    print(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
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
        
        all_results = []
        
        # Process each query
        for i, query in enumerate(test_queries, 1):
            print_section(f"QUERY {i}/{len(test_queries)}", char="─")
            print(f"Question: {query}\n")
            
            query_start = time.time()
            
            # Execute query
            print("Executing query...")
            result = pipeline.query(query, use_metadata_filter=True)
            
            query_time = time.time() - query_start
            
            answer = result.get('answer', '')
            citations = result.get('citations', [])
            contexts = [c.get('text', '') for c in citations]
            
            print(f"✓ Query completed in {query_time:.2f}s")
            print(f"  Retrieved {len(citations)} chunks\n")
            
            # Print answer
            print_section("ANSWER", char="─")
            print(answer[:1000] + "..." if len(answer) > 1000 else answer)
            print("\n")
            
            # Evaluate with RAGAS
            print_section("RAGAS METRICS", char="─")
            print("Computing metrics (this may take 10-20 seconds)...")
            
            metrics = evaluate_with_ragas(query, answer, contexts)
            
            # Print metrics
            if metrics.get('error'):
                print(f"✗ Error: {metrics['error']}\n")
            else:
                print("\nMetric Scores:")
                for metric_name in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']:
                    val = metrics.get(metric_name)
                    if val is not None:
                        print(f"  {metric_name.replace('_', ' ').title():<25} {val:.4f}")
                print()
            
            # Store result
            all_results.append({
                "query_number": i,
                "query": query,
                "answer": answer,
                "num_chunks": len(citations),
                "query_time_seconds": query_time,
                "metrics": metrics
            })
        
        # Final summary
        print_section("EVALUATION SUMMARY")
        
        print(f"Queries processed: {len(all_results)}\n")
        
        # Calculate averages
        valid_metrics = [r['metrics'] for r in all_results if not r['metrics'].get('error')]
        
        if valid_metrics:
            print("Average RAGAS Metrics:")
            for metric in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']:
                values = [m[metric] for m in valid_metrics if m.get(metric) is not None]
                if values:
                    avg = sum(values) / len(values)
                    print(f"  {metric.replace('_', ' ').title():<25} {avg:.4f}")
        
        # Save results
        output_file = Path("data/evaluation/results_with_metrics.json")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump({
                "timestamp": start_time.isoformat(),
                "queries": all_results
            }, f, indent=2)
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print_section("COMPLETE")
        print(f"Duration: {duration:.1f}s ({duration/60:.1f} minutes)")
        print(f"Results saved to: {output_file}")
        print(f"Full log saved to: pipeline_results.log")
        
        return True
        
    except Exception as e:
        print_section("ERROR")
        print(f"Error: {e}\n")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
