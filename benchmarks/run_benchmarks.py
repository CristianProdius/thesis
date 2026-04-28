#!/usr/bin/env python3
"""
Benchmark Suite for God RLM Endpoint

Tests:
1. Simple QA - Baseline performance
2. Long Context QA - Test with large documents
3. Needle in Haystack - Find specific info in large context
4. Multi-hop Reasoning - Questions requiring synthesis
5. Folding Effectiveness - Measure compression and quality

Usage:
    uv run python benchmarks/run_benchmarks.py --test all
    uv run python benchmarks/run_benchmarks.py --test needle
    uv run python benchmarks/run_benchmarks.py --test folding
"""

import argparse
import json
import time
import statistics
from dataclasses import dataclass, field
from typing import Any

import requests


API_BASE = "http://localhost:8000/api"


@dataclass
class BenchmarkResult:
    name: str
    passed: bool
    execution_time: float
    tokens_used: int
    details: dict = field(default_factory=dict)


@dataclass
class BenchmarkSuite:
    results: list[BenchmarkResult] = field(default_factory=list)

    def add(self, result: BenchmarkResult):
        self.results.append(result)

    def summary(self) -> dict:
        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        times = [r.execution_time for r in self.results]
        tokens = [r.tokens_used for r in self.results]

        return {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": f"{passed/total*100:.1f}%" if total > 0 else "N/A",
            "avg_time": f"{statistics.mean(times):.2f}s" if times else "N/A",
            "total_tokens": sum(tokens),
            "results": [
                {
                    "name": r.name,
                    "passed": "✓" if r.passed else "✗",
                    "time": f"{r.execution_time:.2f}s",
                    "tokens": r.tokens_used,
                }
                for r in self.results
            ]
        }


def query_api(context: str, query: str, **kwargs) -> dict:
    """Make a query to the RLM API."""
    payload = {
        "context": context,
        "query": query,
        "model": kwargs.get("model", "gpt-4o-mini"),
        "fold_enabled": kwargs.get("fold_enabled", False),
        "max_iterations": kwargs.get("max_iterations", 10),
    }

    response = requests.post(f"{API_BASE}/v1/query", json=payload, timeout=300)
    return response.json()


def get_total_tokens(usage: dict) -> int:
    """Extract total tokens from usage dict."""
    total = 0
    for model_stats in usage.get("model_usage_summaries", {}).values():
        total += model_stats.get("total_input_tokens", 0)
        total += model_stats.get("total_output_tokens", 0)
    return total


# =============================================================================
# Benchmark Tests
# =============================================================================

def test_simple_qa() -> BenchmarkResult:
    """Test simple question answering."""
    context = """
    Albert Einstein was born on March 14, 1879, in Ulm, Germany.
    He developed the theory of relativity and won the Nobel Prize in Physics in 1921.
    Einstein moved to the United States in 1933 and worked at Princeton University.
    He died on April 18, 1955, in Princeton, New Jersey.
    """

    query = "When and where was Einstein born?"
    expected_keywords = ["march", "14", "1879", "ulm", "germany"]

    start = time.time()
    result = query_api(context, query, max_iterations=5)
    elapsed = time.time() - start

    answer = result.get("result", "").lower()
    passed = sum(1 for kw in expected_keywords if kw in answer) >= 3

    return BenchmarkResult(
        name="Simple QA",
        passed=passed,
        execution_time=elapsed,
        tokens_used=get_total_tokens(result.get("usage", {})),
        details={"answer": result.get("result", "")[:200]}
    )


def test_multi_fact_extraction() -> BenchmarkResult:
    """Test extracting multiple facts."""
    context = """
    Company Report 2024:
    - Revenue: $5.2 billion (up 15% from 2023)
    - Employees: 12,500 worldwide
    - Headquarters: San Francisco, CA
    - Founded: 2010 by Jane Smith and John Doe
    - Products: Cloud services, AI tools, Data analytics
    - Key markets: North America (60%), Europe (25%), Asia (15%)
    """

    query = "What is the company's revenue, employee count, and when was it founded?"
    expected_keywords = ["5.2", "billion", "12,500", "2010"]

    start = time.time()
    result = query_api(context, query, max_iterations=5)
    elapsed = time.time() - start

    answer = result.get("result", "").lower()
    passed = sum(1 for kw in expected_keywords if kw in answer) >= 3

    return BenchmarkResult(
        name="Multi-fact Extraction",
        passed=passed,
        execution_time=elapsed,
        tokens_used=get_total_tokens(result.get("usage", {})),
        details={"answer": result.get("result", "")[:200]}
    )


def test_needle_in_haystack(needle_position: str = "middle") -> BenchmarkResult:
    """Test finding specific information hidden in large context."""

    # Create haystack (filler text)
    filler = "This is some random filler text that doesn't contain the answer. " * 100

    # The needle (what we're looking for)
    needle = "The secret code is ALPHA-7749-BETA."

    # Position the needle
    if needle_position == "start":
        context = needle + "\n\n" + filler
    elif needle_position == "end":
        context = filler + "\n\n" + needle
    else:  # middle
        half = len(filler) // 2
        context = filler[:half] + "\n\n" + needle + "\n\n" + filler[half:]

    query = "What is the secret code mentioned in the document?"

    start = time.time()
    result = query_api(context, query, max_iterations=10)
    elapsed = time.time() - start

    answer = result.get("result", "")
    passed = "ALPHA-7749-BETA" in answer or "alpha-7749-beta" in answer.lower()

    return BenchmarkResult(
        name=f"Needle in Haystack ({needle_position})",
        passed=passed,
        execution_time=elapsed,
        tokens_used=get_total_tokens(result.get("usage", {})),
        details={
            "needle_position": needle_position,
            "context_length": len(context),
            "answer": answer[:200]
        }
    )


def test_reasoning() -> BenchmarkResult:
    """Test multi-step reasoning."""
    context = """
    Train Schedule:
    - Train A departs City X at 9:00 AM, arrives City Y at 11:00 AM
    - Train B departs City Y at 11:30 AM, arrives City Z at 2:00 PM
    - Train C departs City X at 10:00 AM, arrives City Z at 3:30 PM (direct)

    Ticket Prices:
    - Train A: $25
    - Train B: $35
    - Train C: $50
    """

    query = "If I want to go from City X to City Z, which option is cheaper: taking Train A then Train B, or taking Train C directly? How much do I save?"

    start = time.time()
    result = query_api(context, query, max_iterations=10)
    elapsed = time.time() - start

    answer = result.get("result", "").lower()
    # Correct answer: A+B = $60, C = $50, so C is cheaper by $10
    passed = ("50" in answer or "train c" in answer) and ("10" in answer or "cheaper" in answer)

    return BenchmarkResult(
        name="Multi-step Reasoning",
        passed=passed,
        execution_time=elapsed,
        tokens_used=get_total_tokens(result.get("usage", {})),
        details={"answer": result.get("result", "")[:300]}
    )


def test_folding_compression() -> BenchmarkResult:
    """Test context folding with very large context."""

    # Create a large context (~50k characters)
    sections = []
    for i in range(50):
        sections.append(f"""
        Section {i+1}: Analysis of Topic {i+1}

        This section discusses various aspects of topic {i+1}. The main findings
        include several important observations about the subject matter. Research
        indicates that there are multiple factors to consider when evaluating
        this particular area of study.

        Key points for section {i+1}:
        - Finding A: Important discovery related to the topic
        - Finding B: Secondary observation with implications
        - Finding C: Additional context and background information

        The conclusion for this section suggests that further research is needed
        to fully understand the implications of these findings.
        """)

    # Add the key information we want to find
    sections[25] = """
    Section 26: Critical Discovery

    IMPORTANT: The research team discovered that the optimal temperature
    for the reaction is exactly 73.5 degrees Celsius. This was determined
    after extensive testing and validation across multiple laboratories.

    This finding is crucial for the entire project's success.
    """

    context = "\n\n".join(sections)

    query = "What is the optimal temperature for the reaction mentioned in the document?"

    start = time.time()
    result = query_api(
        context,
        query,
        fold_enabled=True,
        max_iterations=15,
        model="gpt-4o-mini"
    )
    elapsed = time.time() - start

    answer = result.get("result", "")
    passed = "73.5" in answer or "73.5 degrees" in answer.lower()

    folding_stats = result.get("folding", {})

    return BenchmarkResult(
        name="Folding Compression",
        passed=passed,
        execution_time=elapsed,
        tokens_used=get_total_tokens(result.get("usage", {})),
        details={
            "context_chars": len(context),
            "answer": answer[:200],
            "sessions_used": folding_stats.get("sessions_used", 1) if folding_stats else 1,
            "compression_ratio": folding_stats.get("compression_ratio", 1.0) if folding_stats else 1.0,
        }
    )


def test_code_analysis() -> BenchmarkResult:
    """Test analyzing code context."""
    context = '''
def calculate_fibonacci(n):
    """Calculate the nth Fibonacci number."""
    if n <= 0:
        return 0
    elif n == 1:
        return 1
    else:
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

def is_prime(num):
    """Check if a number is prime."""
    if num < 2:
        return False
    for i in range(2, int(num ** 0.5) + 1):
        if num % i == 0:
            return False
    return True

def find_prime_fibonacci(limit):
    """Find Fibonacci numbers that are also prime, up to limit."""
    results = []
    n = 1
    while True:
        fib = calculate_fibonacci(n)
        if fib > limit:
            break
        if is_prime(fib):
            results.append(fib)
        n += 1
    return results
'''

    query = "What does the find_prime_fibonacci function do, and what functions does it call?"

    start = time.time()
    result = query_api(context, query, max_iterations=8)
    elapsed = time.time() - start

    answer = result.get("result", "").lower()
    keywords = ["fibonacci", "prime", "calculate_fibonacci", "is_prime"]
    passed = sum(1 for kw in keywords if kw in answer) >= 3

    return BenchmarkResult(
        name="Code Analysis",
        passed=passed,
        execution_time=elapsed,
        tokens_used=get_total_tokens(result.get("usage", {})),
        details={"answer": result.get("result", "")[:300]}
    )


# =============================================================================
# Main Runner
# =============================================================================

def run_all_benchmarks() -> BenchmarkSuite:
    """Run all benchmark tests."""
    suite = BenchmarkSuite()

    tests = [
        ("Simple QA", test_simple_qa),
        ("Multi-fact Extraction", test_multi_fact_extraction),
        ("Needle (Start)", lambda: test_needle_in_haystack("start")),
        ("Needle (Middle)", lambda: test_needle_in_haystack("middle")),
        ("Needle (End)", lambda: test_needle_in_haystack("end")),
        ("Multi-step Reasoning", test_reasoning),
        ("Code Analysis", test_code_analysis),
        ("Folding Compression", test_folding_compression),
    ]

    for name, test_fn in tests:
        print(f"\n{'='*60}")
        print(f"Running: {name}")
        print('='*60)

        try:
            result = test_fn()
            suite.add(result)
            status = "✓ PASSED" if result.passed else "✗ FAILED"
            print(f"Status: {status}")
            print(f"Time: {result.execution_time:.2f}s")
            print(f"Tokens: {result.tokens_used}")
            if result.details.get("answer"):
                print(f"Answer preview: {result.details['answer'][:100]}...")
        except Exception as e:
            print(f"✗ ERROR: {e}")
            suite.add(BenchmarkResult(
                name=name,
                passed=False,
                execution_time=0,
                tokens_used=0,
                details={"error": str(e)}
            ))

    return suite


def main():
    parser = argparse.ArgumentParser(description="Run RLM benchmarks")
    parser.add_argument(
        "--test",
        choices=["all", "simple", "needle", "reasoning", "folding", "code"],
        default="all",
        help="Which test(s) to run"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file for results (JSON)"
    )

    args = parser.parse_args()

    # Check API is running
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        if r.status_code != 200:
            print("ERROR: API not healthy")
            return
    except requests.exceptions.ConnectionError:
        print("ERROR: Cannot connect to API. Is the server running?")
        print("Start it with: uv run uvicorn src.main:app --port 8000")
        return

    print("\n" + "="*60)
    print("   GOD RLM ENDPOINT - BENCHMARK SUITE")
    print("="*60)

    if args.test == "all":
        suite = run_all_benchmarks()
    else:
        suite = BenchmarkSuite()
        test_map = {
            "simple": test_simple_qa,
            "needle": lambda: test_needle_in_haystack("middle"),
            "reasoning": test_reasoning,
            "folding": test_folding_compression,
            "code": test_code_analysis,
        }
        if args.test in test_map:
            result = test_map[args.test]()
            suite.add(result)

    # Print summary
    summary = suite.summary()
    print("\n" + "="*60)
    print("   SUMMARY")
    print("="*60)
    print(f"Total: {summary['total_tests']} | Passed: {summary['passed']} | Failed: {summary['failed']}")
    print(f"Pass Rate: {summary['pass_rate']}")
    print(f"Avg Time: {summary['avg_time']}")
    print(f"Total Tokens: {summary['total_tokens']}")

    print("\nResults:")
    for r in summary['results']:
        print(f"  {r['passed']} {r['name']}: {r['time']}, {r['tokens']} tokens")

    # Save to file if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
