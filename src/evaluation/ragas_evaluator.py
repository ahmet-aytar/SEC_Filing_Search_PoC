"""
RAGAS evaluation for retrieval system
"""
import json
import time
from typing import List, Dict, Optional
from pathlib import Path
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    ContextRelevance
)

# Apply LLM shim to patch any InstructorLLM classes so ragas metric jobs
# that expect async methods (agenerate_prompt/agenerate_text/agenerate) don't fail.
try:
    from .llm_shim import apply_llm_shim
    patched = apply_llm_shim()
    if patched:
        print(f"LLM shim applied to: {patched}")
except Exception:
    # Do not fail import if shim cannot be applied; it's best-effort
    pass

# Create metric instances
faithfulness = Faithfulness()
answer_relevancy = AnswerRelevancy()
context_precision = ContextPrecision()
context_recall = ContextRecall()
context_relevancy = ContextRelevance()

from config.config import PROCESSED_DATA_DIR
from src.retrieval.query_engine import QueryEngine


class RAGASEvaluator:
    """
    Evaluate RAG system using RAGAS metrics
    """

    def __init__(self, query_engine: QueryEngine):
        """
        Initialize evaluator

        Args:
            query_engine: Query engine instance
        """
        self.query_engine = query_engine

        # RAGAS metrics
        self.metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
            context_relevancy
        ]

    def create_evaluation_dataset(self,
                                  test_queries: List[str],
                                  ground_truth_answers: Optional[List[str]] = None) -> Dataset:
        """
        Create evaluation dataset from queries

        Args:
            test_queries: List of test queries
            ground_truth_answers: Optional ground truth answers for context_recall

        Returns:
            HuggingFace Dataset for RAGAS evaluation
        """
        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": []
        }

        for idx, query in enumerate(test_queries):
            # Get result from query engine
            result = self.query_engine.query(
                query=query,
                use_metadata_filter=True
            )

            # Extract contexts from citations
            contexts = [
                citation["context"] + " " + citation["text_preview"]
                for citation in result["citations"]
            ]

            data["question"].append(query)
            data["answer"].append(result["answer"])
            data["contexts"].append(contexts)

            # Add ground truth if available
            if ground_truth_answers and idx < len(ground_truth_answers):
                data["ground_truth"].append(ground_truth_answers[idx])
            else:
                # If no ground truth, use empty string (some metrics don't require it)
                data["ground_truth"].append("")

        return Dataset.from_dict(data)

    def evaluate_with_metadata_filter(self,
                                     test_queries: List[str],
                                     ground_truth_answers: Optional[List[str]] = None) -> Dict:
        """
        Evaluate system WITH metadata filtering

        Args:
            test_queries: List of test queries
            ground_truth_answers: Optional ground truth answers

        Returns:
            Evaluation results dictionary
        """
        print("Evaluating WITH metadata filtering...")

        # Configure query engine to use metadata filter
        original_setting = True  # Assuming default is True

        evaluation_data = []
        query_times = []

        for idx, query in enumerate(test_queries):
            print(f"\nProcessing query {idx + 1}/{len(test_queries)}: {query}")

            # Time the query
            start_time = time.time()
            result = self.query_engine.query(
                query=query,
                use_metadata_filter=True
            )
            end_time = time.time()
            query_time = end_time - start_time
            query_times.append(query_time)

            print(f"  Query completed in {query_time:.2f} seconds")

            # Extract contexts from citations
            contexts = []
            for citation in result["citations"]:
                context_text = citation["context"]
                if citation.get("text_preview"):
                    context_text += " " + citation["text_preview"]
                contexts.append(context_text)

            eval_item = {
                "question": query,
                "answer": result["answer"],
                "contexts": contexts,
                "ground_truth": ground_truth_answers[idx] if ground_truth_answers and idx < len(ground_truth_answers) else "",
                "query_time": query_time
            }

            evaluation_data.append(eval_item)

        # Evaluate per query to avoid parallel evaluation issues and allow per-query timing
        metrics_to_use = [
            faithfulness,
            answer_relevancy,
            context_relevancy,
        ]

        if ground_truth_answers and any(gt for gt in ground_truth_answers):
            metrics_to_use.extend([context_precision, context_recall])

        per_query_results = []

        for item in evaluation_data:
            single_ds = Dataset.from_dict({
                "question": [item["question"]],
                "answer": [item["answer"]],
                "contexts": [item["contexts"]],
                "ground_truth": [item["ground_truth"]]
            })

            try:
                res = evaluate(single_ds, metrics=metrics_to_use)
                res = self._normalize_results(res)
            except Exception as e:
                # Log and continue; fill with empty dict so aggregation can handle missing
                print(f"RAGAS evaluation failed for query '{item['question'][:60]}...': {e}")
                res = {}

            per_query_results.append(res)

        # Aggregate per-query metric scores by averaging values where available
        aggregated = {}
        metric_counts = {}

        for res in per_query_results:
            if not isinstance(res, dict):
                continue
            for k, v in res.items():
                try:
                    val = float(v)
                except Exception:
                    continue
                aggregated[k] = aggregated.get(k, 0.0) + val
                metric_counts[k] = metric_counts.get(k, 0) + 1

        results = {}
        for k, total in aggregated.items():
            results[k] = total / metric_counts.get(k, 1)

        # Calculate timing statistics
        avg_time = sum(query_times) / len(query_times)
        min_time = min(query_times)
        max_time = max(query_times)
        total_time = sum(query_times)

        return {
            "with_metadata_filter": True,
            "results": results,
            "num_queries": len(test_queries),
            "query_times": query_times,
            "timing_stats": {
                "average_time": avg_time,
                "min_time": min_time,
                "max_time": max_time,
                "total_time": total_time
            }
        }

    def evaluate_without_metadata_filter(self,
                                        test_queries: List[str],
                                        ground_truth_answers: Optional[List[str]] = None) -> Dict:
        """
        Evaluate system WITHOUT metadata filtering

        Args:
            test_queries: List of test queries
            ground_truth_answers: Optional ground truth answers

        Returns:
            Evaluation results dictionary
        """
        print("Evaluating WITHOUT metadata filtering...")

        evaluation_data = []
        query_times = []

        for idx, query in enumerate(test_queries):
            print(f"\nProcessing query {idx + 1}/{len(test_queries)}: {query}")

            # Time the query
            start_time = time.time()
            result = self.query_engine.query(
                query=query,
                use_metadata_filter=False
            )
            end_time = time.time()
            query_time = end_time - start_time
            query_times.append(query_time)

            print(f"  Query completed in {query_time:.2f} seconds")

            # Extract contexts from citations
            contexts = []
            for citation in result["citations"]:
                context_text = citation["context"]
                if citation.get("text_preview"):
                    context_text += " " + citation["text_preview"]
                contexts.append(context_text)

            eval_item = {
                "question": query,
                "answer": result["answer"],
                "contexts": contexts,
                "ground_truth": ground_truth_answers[idx] if ground_truth_answers and idx < len(ground_truth_answers) else "",
                "query_time": query_time
            }

            evaluation_data.append(eval_item)

        metrics_to_use = [
            faithfulness,
            answer_relevancy,
            context_relevancy,
        ]

        if ground_truth_answers and any(gt for gt in ground_truth_answers):
            metrics_to_use.extend([context_precision, context_recall])

        per_query_results = []

        for item in evaluation_data:
            single_ds = Dataset.from_dict({
                "question": [item["question"]],
                "answer": [item["answer"]],
                "contexts": [item["contexts"]],
                "ground_truth": [item["ground_truth"]]
            })

            try:
                res = evaluate(single_ds, metrics=metrics_to_use)
                res = self._normalize_results(res)
            except Exception as e:
                print(f"RAGAS evaluation failed for query '{item['question'][:60]}...': {e}")
                res = {}

            per_query_results.append(res)

        # Aggregate per-query metric scores by averaging values where available
        aggregated = {}
        metric_counts = {}

        for res in per_query_results:
            if not isinstance(res, dict):
                continue
            for k, v in res.items():
                try:
                    val = float(v)
                except Exception:
                    continue
                aggregated[k] = aggregated.get(k, 0.0) + val
                metric_counts[k] = metric_counts.get(k, 0) + 1

        results = {}
        for k, total in aggregated.items():
            results[k] = total / metric_counts.get(k, 1)

        # Calculate timing statistics
        avg_time = sum(query_times) / len(query_times)
        min_time = min(query_times)
        max_time = max(query_times)
        total_time = sum(query_times)

        return {
            "with_metadata_filter": False,
            "results": results,
            "num_queries": len(test_queries),
            "query_times": query_times,
            "timing_stats": {
                "average_time": avg_time,
                "min_time": min_time,
                "max_time": max_time,
                "total_time": total_time
            }
        }

    def compare_evaluation(self,
                          test_queries: List[str],
                          ground_truth_answers: Optional[List[str]] = None,
                          output_path: Optional[Path] = None) -> Dict:
        """
        Compare evaluation with and without metadata filtering

        Args:
            test_queries: List of test queries
            ground_truth_answers: Optional ground truth answers
            output_path: Path to save comparison results

        Returns:
            Comparison dictionary
        """
        print("\n" + "="*80)
        print("RAGAS EVALUATION COMPARISON")
        print("="*80)

        # Evaluate with metadata filter
        with_filter = self.evaluate_with_metadata_filter(
            test_queries,
            ground_truth_answers
        )

        # Evaluate without metadata filter
        without_filter = self.evaluate_without_metadata_filter(
            test_queries,
            ground_truth_answers
        )

        # Create comparison
        comparison = {
            "test_queries": test_queries,
            "with_metadata_filter": with_filter,
            "without_metadata_filter": without_filter,
            "comparison_summary": self._create_comparison_summary(
                with_filter["results"],
                without_filter["results"]
            )
        }

        # Save results
        if output_path is None:
            output_path = PROCESSED_DATA_DIR / "ragas_evaluation_comparison.json"

        with open(output_path, 'w') as f:
            # Convert results to JSON-serializable format
            json_comparison = {
                "test_queries": comparison["test_queries"],
                "with_metadata_filter": {
                    "metrics": {k: float(v) for k, v in with_filter["results"].items()},
                    "num_queries": with_filter["num_queries"]
                },
                "without_metadata_filter": {
                    "metrics": {k: float(v) for k, v in without_filter["results"].items()},
                    "num_queries": without_filter["num_queries"]
                },
                "comparison_summary": comparison["comparison_summary"]
            }
            json.dump(json_comparison, f, indent=2)

        print(f"\nComparison results saved to {output_path}")

        # Print summary
        self._print_comparison_summary(comparison["comparison_summary"])

        return comparison

    def _create_comparison_summary(self,
                                   with_filter_results: Dict,
                                   without_filter_results: Dict) -> Dict:
        """Create comparison summary"""
        summary = {}

        for metric in with_filter_results.keys():
            if metric in without_filter_results:
                with_score = float(with_filter_results[metric])
                without_score = float(without_filter_results[metric])
                improvement = with_score - without_score
                improvement_pct = (improvement / without_score * 100) if without_score > 0 else 0

                summary[metric] = {
                    "with_filter": with_score,
                    "without_filter": without_score,
                    "improvement": improvement,
                    "improvement_percentage": improvement_pct
                }

        return summary

    def _normalize_results(self, results) -> Dict:
        """Convert ragas EvaluationResult or other result objects into a plain dict.

        Tries several common conversions: dict -> to_dict() -> __dict__ -> vars(). If none
        work, returns an empty dict.
        """
        # If it's already a dict, return as-is
        if isinstance(results, dict):
            return results

        # Common API: provide a to_dict() method
        if hasattr(results, 'to_dict') and callable(getattr(results, 'to_dict')):
            try:
                return results.to_dict()
            except Exception:
                pass

        # Fallback to __dict__
        try:
            return dict(vars(results))
        except Exception:
            pass

        # Try casting to dict (for mapping-like objects)
        try:
            return dict(results)
        except Exception:
            pass

        # Last resort: return empty dict and log
        print("Warning: Unable to normalize evaluation results to dict; returning empty dict")
        return {}

    def _print_comparison_summary(self, summary: Dict):
        """Print comparison summary"""
        print("\n" + "="*80)
        print("COMPARISON SUMMARY")
        print("="*80)

        for metric, scores in summary.items():
            print(f"\n{metric.upper()}:")
            print(f"  With metadata filter:    {scores['with_filter']:.4f}")
            print(f"  Without metadata filter: {scores['without_filter']:.4f}")
            print(f"  Improvement:             {scores['improvement']:+.4f} ({scores['improvement_percentage']:+.2f}%)")


def get_default_test_queries() -> List[str]:
    """
    Get default test queries matching the original requirements

    Returns:
        List of test queries
    """
    return [
        "Extract paragraphs about cybersecurity governance or incident response plans",
        "Sections describing dividend policy changes or capital allocation strategy",
        "Disclosures referencing human-rights due diligence in supply chains",
        "Descriptions of material weakness remediation in internal controls",
        "Find where companies mention AI ethics or responsible AI in filings",
        "Examples of data-privacy risk language referencing GDPR or CCPA"
    ]


def main():
    """Example usage"""
    # This would be called after the full pipeline is set up
    test_queries = get_default_test_queries()

    print("Default test queries:")
    for idx, query in enumerate(test_queries, 1):
        print(f"{idx}. {query}")


if __name__ == "__main__":
    main()
