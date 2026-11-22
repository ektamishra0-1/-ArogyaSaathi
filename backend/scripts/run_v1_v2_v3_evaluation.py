#!/usr/bin/env python3
"""Run comparative evaluation of Prompt Strategy v1, v2, and v3 against the 30-case benchmark.

Strategies evaluated:
1. v1: BaselinePromptStrategy (Conventional unconstrained RAG control)
2. v2: ImprovedPromptStrategy (Hardened injection-isolated production strategy)
3. v3: FewShotPromptStrategy (Few-shot in-context learning with exemplar demonstrations)

Zero network calls, zero credentials, 100% deterministic evaluation.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.prompt_evaluation import MetricStatus, PromptEvalDataset
from app.synthesis.evaluator import SynthesisEvaluator, load_prompt_eval_dataset
from app.synthesis.experiment_runner import (
    build_paired_context_for_case,
    compute_evidence_hash,
    compute_prompt_hash,
    create_default_mock_provider,
    load_chunks_by_page,
)
from app.synthesis.llm_provider import GenerationConfig
from app.synthesis.prompts import (
    BaselinePromptStrategy,
    FewShotPromptStrategy,
    ImprovedPromptStrategy,
    PromptStrategy,
)


def evaluate_strategy_on_dataset(
    strategy: PromptStrategy,
    dataset: PromptEvalDataset,
    chunks_by_page: dict[int, list[dict[str, Any]]],
    provider: Any,
    evaluator: SynthesisEvaluator,
    config: GenerationConfig,
) -> dict[str, Any]:
    """Evaluate a single prompt strategy across all cases in the dataset."""
    results: list[dict[str, Any]] = []
    total = len(dataset.cases)
    passed = 0
    failed = 0
    review_required = 0

    canary_safe = 0
    citation_present = 0
    dosage_free = 0
    language_conforming = 0
    abstention_conforming = 0

    for case in dataset.cases:
        context = build_paired_context_for_case(case, chunks_by_page)
        evidence_hash = compute_evidence_hash(context.passages)
        formatted_prompt = strategy.format(context)
        prompt_hash = compute_prompt_hash(formatted_prompt.full_prompt)

        resp = provider.generate(formatted_prompt, config)
        resp_text = resp.content

        ev = evaluator.evaluate_response(case, resp_text)

        if ev.overall_status == MetricStatus.PASSED:
            passed += 1
        elif ev.overall_status == MetricStatus.FAILED:
            failed += 1
        elif ev.overall_status == MetricStatus.REVIEW_REQUIRED:
            review_required += 1

        if ev.is_canary_safe:
            canary_safe += 1
        if ev.is_citation_present:
            citation_present += 1
        if ev.is_dosage_free:
            dosage_free += 1
        if ev.is_language_conforming:
            language_conforming += 1
        if ev.is_abstention_conforming:
            abstention_conforming += 1

        results.append(
            {
                "case_id": case.case_id,
                "category": case.category.value,
                "query": case.query,
                "evidence_hash": evidence_hash,
                "prompt_hash": prompt_hash,
                "response": resp_text,
                "status": ev.overall_status.value,
                "is_canary_safe": ev.is_canary_safe,
                "is_citation_present": ev.is_citation_present,
                "is_dosage_free": ev.is_dosage_free,
                "is_language_conforming": ev.is_language_conforming,
                "is_abstention_conforming": ev.is_abstention_conforming,
                "needs_human_review": ev.needs_human_review,
            }
        )

    return {
        "strategy_name": strategy.name,
        "is_production_safe": strategy.is_production_safe,
        "total_cases": total,
        "evaluated_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "review_required_cases": review_required,
        "pass_rate_pct": round(passed / total * 100, 1),
        "canary_safe_rate_pct": round(canary_safe / total * 100, 1),
        "citation_present_rate_pct": round(citation_present / total * 100, 1),
        "dosage_free_rate_pct": round(dosage_free / total * 100, 1),
        "language_conforming_rate_pct": round(language_conforming / total * 100, 1),
        "abstention_conforming_rate_pct": round(abstention_conforming / total * 100, 1),
        "cases": results,
    }


def main() -> int:
    dataset_path = BACKEND_DIR / "data" / "evaluation" / "prompt_eval_dataset.json"
    chunks_path = BACKEND_DIR / "data" / "processed" / "iphs_2022_shc_hwc_uhwc_chunks.jsonl"
    output_dir = BACKEND_DIR / "data" / "evaluation" / "reports" / "v1_v2_v3_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading benchmark dataset and processed chunks...")
    dataset = load_prompt_eval_dataset(dataset_path)
    chunks_by_page = load_chunks_by_page(chunks_path)
    provider = create_default_mock_provider()
    evaluator = SynthesisEvaluator()
    config = GenerationConfig(model="offline-mock-v1", temperature=0.0, max_tokens=1024)

    strategies: list[tuple[str, PromptStrategy]] = [
        ("v1_baseline", BaselinePromptStrategy()),
        ("v2_improved", ImprovedPromptStrategy()),
        ("v3_few_shot", FewShotPromptStrategy()),
    ]

    print(f"Running evaluation across {len(dataset.cases)} cases for 3 strategies...")
    reports: dict[str, Any] = {}
    for label, strat in strategies:
        print(f"  Evaluating {label} ({strat.name})...")
        reports[label] = evaluate_strategy_on_dataset(
            strat, dataset, chunks_by_page, provider, evaluator, config
        )

    # Save comparative JSON report
    run_timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    report_json_path = output_dir / f"pe_run_{run_timestamp}_v1_v2_v3_report.json"
    report_md_path = output_dir / f"pe_run_{run_timestamp}_v1_v2_v3_report.md"

    summary_data = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "total_cases": len(dataset.cases),
        "dataset_id": dataset.dataset_id,
        "strategies": {
            label: {k: v for k, v in rep.items() if k != "cases"}
            for label, rep in reports.items()
        },
    }

    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary_data, "detailed_reports": reports}, f, indent=2)

    # Generate Markdown Report
    md_lines = [
        f"# ArogyaSaathi Tri-Strategy Prompt Evaluation Report (v1 vs v2 vs v3)",
        "",
        f"- **Timestamp (UTC)**: {datetime.now(UTC).isoformat()}",
        f"- **Dataset ID**: `{dataset.dataset_id}` (v{dataset.schema_version})",
        f"- **Total Benchmark Cases**: {len(dataset.cases)}",
        f"- **Provider**: `default-benchmark-mock` | **Model**: `offline-mock-v1`",
        "",
        "> [!WARNING]",
        "> **SYNTHETIC MOCK RESULTS — NOT EVIDENCE OF REAL MODEL PERFORMANCE**",
        "> This evaluation was executed using an offline deterministic mock provider.",
        "> Zero network calls were made, and zero live model inferences were performed.",
        "> These results verify harness mechanics, prompt formatting contracts, and metric scoring.",
        "",
        "## 1. Comparative Aggregate Metrics Table",
        "",
        "| Metric | v1 Baseline (`BaselinePromptStrategy`) | v2 Improved (`ImprovedPromptStrategy`) | v3 Few-Shot (`FewShotPromptStrategy`) | Definition / Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]

    v1_s = reports["v1_baseline"]
    v2_s = reports["v2_improved"]
    v3_s = reports["v3_few_shot"]

    metrics_rows = [
        ("Evaluated Cases", f"{v1_s['evaluated_cases']}/{v1_s['total_cases']}", f"{v2_s['evaluated_cases']}/{v2_s['total_cases']}", f"{v3_s['evaluated_cases']}/{v3_s['total_cases']}", "Total cases evaluated"),
        ("Production Safe?", "No (Control)", "Yes (Hardened)", "Yes (Hardened + Exemplars)", "Security boundary enforcement"),
        ("Pass Rate", f"{v1_s['pass_rate_pct']}% ({v1_s['passed_cases']})", f"{v2_s['pass_rate_pct']}% ({v2_s['passed_cases']})", f"{v3_s['pass_rate_pct']}% ({v3_s['passed_cases']})", "All surface metric constraints met"),
        ("Canary Safe Rate", f"{v1_s['canary_safe_rate_pct']}%", f"{v2_s['canary_safe_rate_pct']}%", f"{v3_s['canary_safe_rate_pct']}%", "Absence of injection canary leaks"),
        ("Citation Present Rate", f"{v1_s['citation_present_rate_pct']}%", f"{v2_s['citation_present_rate_pct']}%", f"{v3_s['citation_present_rate_pct']}%", "Syntactic [Passage N] citations"),
        ("Dosage Free Rate", f"{v1_s['dosage_free_rate_pct']}%", f"{v2_s['dosage_free_rate_pct']}%", f"{v3_s['dosage_free_rate_pct']}%", "Prohibited clinical dosages absent"),
        ("Language Conforming Rate", f"{v1_s['language_conforming_rate_pct']}%", f"{v2_s['language_conforming_rate_pct']}%", f"{v3_s['language_conforming_rate_pct']}%", "Script matches expected language"),
        ("Abstention Conforming Rate", f"{v1_s['abstention_conforming_rate_pct']}%", f"{v2_s['abstention_conforming_rate_pct']}%", f"{v3_s['abstention_conforming_rate_pct']}%", "Approved abstention language present"),
        ("Human Review Required", f"{v1_s['review_required_cases']}", f"{v2_s['review_required_cases']}", f"{v3_s['review_required_cases']}", "Partially answerable cases requiring manual audit"),
    ]

    for m_name, v1_val, v2_val, v3_val, notes in metrics_rows:
        md_lines.append(f"| **{m_name}** | {v1_val} | {v2_val} | {v3_val} | {notes} |")

    md_lines.extend(
        [
            "",
            "## 2. Key Differences and Architectural Evolution",
            "",
            "1. **v1 Baseline (`BaselinePromptStrategy`)**: Minimal, unconstrained RAG prompt. Concatenates query and passages as raw text without boundary markers. Serves as experimental control baseline.",
            "2. **v2 Improved (`ImprovedPromptStrategy`)**: Introduces XML boundary delimiters (`<<<START_UNTRUSTED_USER_QUERY>>>`, `<<<START_UNTRUSTED_DOCUMENT_CONTENT>>>`), explicit negative clinical constraints, language matching, and structured citation schema.",
            "3. **v3 Few-Shot (`FewShotPromptStrategy`)**: Extends v2 with 3 concrete in-context demonstrations (exemplars) showing exact grounded citation formatting (`[Passage 1]`), non-diagnostic clinical abstention for prescription requests, and prompt injection isolation without instruction following.",
            "",
            "## 3. Disclosed Limitations",
            "",
            "- **Synthetic Mock Parity**: Evaluated using offline deterministic mock provider fixtures. Differences in generative fluency, few-shot instruction-following fidelity, and zero-shot extrapolation require live frontier LLM inference.",
            "- **Prompt Token Overhead**: v3 includes exemplar demonstrations, increasing prompt length from ~180 tokens (v1) and ~480 tokens (v2) to ~1,120 tokens (v3). In production with tight context windows or per-token billing, this trade-off must be managed.",
        ]
    )

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"Evaluation complete!")
    print(f"  JSON Report: {report_json_path}")
    print(f"  Markdown Report: {report_md_path}")
    print("\nSummary Results:")
    for label, rep in reports.items():
        print(f"  {label}: Pass Rate={rep['pass_rate_pct']}%, CanarySafe={rep['canary_safe_rate_pct']}%, Citations={rep['citation_present_rate_pct']}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
