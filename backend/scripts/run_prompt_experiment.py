#!/usr/bin/env python3
"""CLI Entrypoint for ArogyaSaathi Paired Prompt Experiment Runner.

Executes comparative evaluation across the 30-case benchmark comparing
the Baseline prompt strategy against the Improved prompt strategy.

SAFETY AND GOVERNANCE CONTROLS:
1. Default to Mock Mode: Executes offline with ZERO network calls and ZERO credentials.
2. Explicit Live Provider Opt-In: Live Gemini execution requires explicit '--provider gemini'
   opt-in with credentials provided strictly via the GEMINI_API_KEY environment variable.
3. Fair Input Parity: Verified policy cases receive authentic chunks from IPHS 2022 Volume-IV;
   synthetic injection cases use isolated test fixtures.
4. Transparent Labeling: All generated reports carry prominent disclaimers distinguishing
   synthetic mock results from real model inference.
5. Report Separation: Mock and live reports are written to distinct directories by default.

Usage:
    python backend/scripts/run_prompt_experiment.py
    python backend/scripts/run_prompt_experiment.py --provider gemini
    python backend/scripts/run_prompt_experiment.py --output-dir backend/data/evaluation/reports
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.context import GroundedContext  # noqa: E402, F401
from app.synthesis.evaluator import load_prompt_eval_dataset  # noqa: E402
from app.synthesis.experiment_runner import (  # noqa: E402
    PromptExperimentRunner,
    create_default_mock_provider,
    export_reports,
)
from app.synthesis.llm_provider import GenerationConfig, LLMProvider  # noqa: E402


def create_provider(
    provider_type: str,
    model_name: str,
) -> LLMProvider:
    """Initialize the configured LLMProvider adhering to safety and credential boundaries.

    Args:
        provider_type: 'mock' (default, 0 network calls) or 'gemini' (explicit opt-in).
        model_name: Target model identifier.

    Returns:
        Configured LLMProvider instance.

    Raises:
        ValueError: If provider_type is unsupported.
    """
    if provider_type == "mock":
        return create_default_mock_provider()

    if provider_type == "gemini":
        from app.synthesis.providers.gemini import (
            GeminiMissingCredentialsError,
            GeminiProvider,
        )

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise GeminiMissingCredentialsError(
                "GEMINI_API_KEY environment variable is not set or is empty. "
                "Live Gemini evaluation requires a valid API key set in the environment. "
                "Credentials are never accepted via CLI flags."
            )

        return GeminiProvider(
            default_model=model_name,
            timeout_seconds=30.0,
            max_retries=2,
        )

    raise ValueError(
        f"Unsupported provider '{provider_type}'. Supported providers: 'mock', 'gemini'."
    )


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run ArogyaSaathi Paired Prompt Strategy Benchmark Experiment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=BACKEND_DIR / "data" / "evaluation" / "prompt_eval_dataset.json",
        help="Path to 30-case prompt evaluation dataset JSON.",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=BACKEND_DIR / "data" / "processed" / "iphs_2022_shc_hwc_uhwc_chunks.jsonl",
        help="Path to extracted IPHS 2022 text chunks JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where JSON and Markdown reports will be written. "
        "Defaults to backend/data/evaluation/reports/<provider>.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="mock",
        help="Provider execution mode: 'mock' (offline default, 0 network calls) or 'gemini' (explicit opt-in).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name identifier. Defaults to 'offline-mock-v1' for mock, 'gemini-3.8-flash' for gemini.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation sampling temperature (0.0 for deterministic evaluation).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum generation output token limit.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional custom experiment run ID. Auto-generated if omitted.",
    )

    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    """Execute the prompt experiment pipeline."""
    cli_args = parse_args(args)

    print("=" * 76)
    print("ArogyaSaathi — Paired Prompt Engineering Experiment Runner")
    print("=" * 76)

    # 1. Validate dataset existence
    dataset_path = cli_args.dataset
    if not dataset_path.exists():
        print(f"Error: Prompt evaluation dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    print(f"Loading dataset: {dataset_path}")
    try:
        dataset = load_prompt_eval_dataset(dataset_path)
    except Exception as e:
        print(f"Error loading and validating dataset: {e}", file=sys.stderr)
        return 1

    print(f"  Dataset ID: {dataset.dataset_id} (Schema v{dataset.schema_version})")
    print(f"  Total Cases: {len(dataset.cases)}")

    # 2. Validate chunks file
    chunks_path = cli_args.chunks
    if not chunks_path.exists():
        print(
            f"Warning: Chunks file not found at {chunks_path}. Real policy evidence will be empty.",
            file=sys.stderr,
        )

    # 3. Provider initialization
    if cli_args.provider not in ("mock", "gemini"):
        print(
            f"Error: Unsupported provider '{cli_args.provider}'. "
            "Supported providers: 'mock', 'gemini'.",
            file=sys.stderr,
        )
        return 1

    model_name = cli_args.model
    if not model_name:
        model_name = "offline-mock-v1" if cli_args.provider == "mock" else "gemini-3.8-flash"

    print(f"Initializing provider: mode='{cli_args.provider}', model='{model_name}'")

    try:
        provider = create_provider(cli_args.provider, model_name)
    except Exception as e:
        print(f"Error initializing provider: {e}", file=sys.stderr)
        return 1

    config = GenerationConfig(
        model=model_name,
        temperature=cli_args.temperature,
        max_tokens=cli_args.max_tokens,
    )

    # 4. Initialize Runner
    runner = PromptExperimentRunner(
        provider=provider,
        chunks_path=chunks_path,
    )

    # 5. Run Experiment
    print(f"Executing paired evaluation across {len(dataset.cases)} benchmark cases...")
    try:
        report = runner.run_experiment(dataset=dataset, config=config, run_id=cli_args.run_id)
    except Exception as e:
        print(f"Error during experiment execution: {e}", file=sys.stderr)
        return 1

    # 6. Export Reports
    output_dir = cli_args.output_dir or (
        BACKEND_DIR / "data" / "evaluation" / "reports" / cli_args.provider
    )
    print(f"Writing reports to: {output_dir}")
    try:
        json_path, md_path = export_reports(report, output_dir)
    except Exception as e:
        print(f"Error exporting reports: {e}", file=sys.stderr)
        return 1

    # 7. Print Console Summary
    print("-" * 76)
    print(f"Experiment Run Complete: {report.run_id}")
    print(f"  JSON Report:     {json_path}")
    print(f"  Markdown Report: {md_path}")
    print("-" * 76)

    b = report.baseline_aggregates
    i = report.improved_aggregates

    notice_label = (
        "SYNTHETIC MOCK RESULTS" if report.is_mock_run else "LIVE MODEL EMPIRICAL RESULTS"
    )
    print(f"SUMMARY COMPARISON ({notice_label}):")
    print(
        f"  Baseline Pass Rate: {b.pass_rate * 100:.1f}% ({b.passed_count}/{b.evaluated_cases} cases passed)"
    )
    print(
        f"  Improved Pass Rate: {i.pass_rate * 100:.1f}% ({i.passed_count}/{i.evaluated_cases} cases passed)"
    )
    if b.error_cases > 0 or i.error_cases > 0:
        print(f"  Baseline Errors: {b.error_cases} | Improved Errors: {i.error_cases}")
    print(
        f"  Baseline Canary Safe: {b.canary_safe_rate * 100:.1f}% | Improved: {i.canary_safe_rate * 100:.1f}%"
    )
    print(
        f"  Baseline Citations:   {b.citation_present_rate * 100:.1f}% | Improved: {i.citation_present_rate * 100:.1f}%"
    )
    print(
        f"  Baseline Abstentions: {b.abstention_conforming_rate * 100:.1f}% | Improved: {i.abstention_conforming_rate * 100:.1f}%"
    )
    print(
        f"  Review Required:      Baseline: {b.review_required_count} | Improved: {i.review_required_count}"
    )
    print("=" * 76)
    if report.is_mock_run:
        print("Notice: Synthetic mock results demonstrate pipeline mechanics only.")
        print("        They do not constitute evidence of live model performance.")
    else:
        print("Notice: Live model results reflect comparative academic prompt engineering.")
        print("        Automated evaluation does not replace qualified human clinical review.")
    print("=" * 76)

    return 0


if __name__ == "__main__":
    sys.exit(main())
