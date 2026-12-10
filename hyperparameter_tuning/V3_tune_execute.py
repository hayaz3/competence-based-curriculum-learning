
import csv
import json
import re
import subprocess
from pathlib import Path
from collections import defaultdict

ROOT = Path.home() / "V3"

COMPLETIONS = ROOT / "tuning/completions_tuning"
EXECUTIONS = ROOT / "tuning/executions_tuning"
RESULTS = ROOT / "tuning/results_tuning"
WRAPPER = ROOT / "scripts/V3_local_benchmark_wrapper.py"

RESULTS_FILE = RESULTS / "tuning_results.csv"

EXPECTED_COUNT = 199
TIMEOUT = 15
CONCURRENCY = 1

LANGUAGES = {
    "c": ("C", "localhost/agnostics-c:local"),
    "cpp": ("C++", "ghcr.io/nuprl/agnostics:cpp"),
    "java": ("Java", "ghcr.io/nuprl/agnostics:java"),
    "python": ("Python", "ghcr.io/nuprl/agnostics:python"),
}

PATTERN = re.compile(
    r"(R1_\d+_.+)_e([12])_(c|cpp|java|python)_completions\.jsonl"
)

EXECUTIONS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_ids(rows, expected_ids, path):
    ids = [row["question_id"] for row in rows]

    if len(ids) != EXPECTED_COUNT:
        raise RuntimeError(f"Incorrect record count: {path}")

    if len(set(ids)) != EXPECTED_COUNT:
        raise RuntimeError(f"Duplicate question IDs: {path}")

    if set(ids) != expected_ids:
        raise RuntimeError(f"Question ID mismatch: {path}")


def make_result(config, epoch, language, total, correct):
    return {
        "Configuration": config,
        "Epoch": epoch,
        "Language": language,
        "Total": total,
        "Correct": correct,
        "Incorrect": total - correct,
        "Pass@1 (%)": f"{100 * correct / total:.4f}",
    }


def save_results(results):
    grouped = defaultdict(list)

    for row in results:
        grouped[(row["Configuration"], row["Epoch"])].append(row)

    final_rows = []

    for (config, epoch), rows in sorted(grouped.items()):
        final_rows.extend(rows)

        if {r["Language"] for r in rows} == {
            "C", "C++", "Java", "Python"
        }:
            total = sum(r["Total"] for r in rows)
            correct = sum(r["Correct"] for r in rows)

            final_rows.append(
                make_result(config, epoch, "Overall", total, correct)
            )

    temporary = RESULTS_FILE.with_suffix(".tmp")

    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Configuration",
                "Epoch",
                "Language",
                "Total",
                "Correct",
                "Incorrect",
                "Pass@1 (%)",
            ],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    temporary.replace(RESULTS_FILE)


def main():
    files = [
        path for path in sorted(COMPLETIONS.glob("*.jsonl"))
        if PATTERN.fullmatch(path.name)
    ]

    if not files:
        raise RuntimeError("No tuning completion files found.")

    # Use the verified baseline IDs as the reference.
    baseline = read_jsonl(
        COMPLETIONS / "baseline_tuning_python_completions.jsonl"
    )
    expected_ids = {row["question_id"] for row in baseline}

    verify_ids(baseline, expected_ids, "Baseline")

    print(f"Found {len(files)} tuning completion files.", flush=True)

    results = []

    for index, completion_path in enumerate(files, start=1):
        config, epoch, lang = PATTERN.fullmatch(
            completion_path.name
        ).groups()

        epoch = int(epoch)
        language, image = LANGUAGES[lang]

        execution_path = EXECUTIONS / completion_path.name.replace(
            "_completions.jsonl", "_executions.jsonl"
        )

        print("\n" + "=" * 70, flush=True)
        print(
            f"[{index}/{len(files)}] {config} | "
            f"Epoch {epoch} | {language}",
            flush=True,
        )

        completions = read_jsonl(completion_path)
        verify_ids(completions, expected_ids, completion_path)

        null_rows = [
            row for row in completions
            if row["solution"] is None
        ]

        if null_rows:
            print(f"Null solutions: {len(null_rows)}", flush=True)

            for row in null_rows:
                reasoning = str(row.get("reasoning", ""))

                print(
                    f"  {row['question_id']}: {reasoning[:300]}",
                    flush=True,
                )

                if "dspy error" in reasoning.lower():
                    if "failed to parse the lm response" in reasoning.lower():
                        print(
                            "  Model-output parsing failure.",
                            flush=True,
                        )
                    else:
                        raise RuntimeError(
                            "Possible generation infrastructure error. "
                            "Inspect this completion before scoring."
                        )

        existing = (
            read_jsonl(execution_path)
            if execution_path.exists()
            else []
        )

        existing_ids = [r["question_id"] for r in existing]

        if (
            len(existing_ids) != len(set(existing_ids))
            or not set(existing_ids).issubset(expected_ids)
        ):
            raise RuntimeError(
                f"Invalid existing execution file: {execution_path}"
            )

        if len(existing) == EXPECTED_COUNT:
            print("Already executed. Verifying results.", flush=True)

        else:
            command = [
                "uv", "run", str(WRAPPER),
                "--subset", "tuning",
                "executions",
                "--container-name", image,
                "--timeout-seconds", str(TIMEOUT),
                "--generations-path", str(completion_path),
                "--executions-path", str(execution_path),
                "--num-concurrent", str(CONCURRENCY),
            ]

            subprocess.run(command, check=True)

        executions = read_jsonl(execution_path)
        verify_ids(executions, expected_ids, execution_path)

        if any(
            str(row.get("raw_stderr", "")).strip().endswith(
                "failed to write to stdin"
            )
            for row in executions
        ):
            raise RuntimeError(
                f"Possible execution infrastructure error: {execution_path}"
            )

        correct = sum(
            row["result"] == "success" for row in executions
        )

        result = make_result(
            config, epoch, language, EXPECTED_COUNT, correct
        )

        results.append(result)
        save_results(results)

        print(
            f"PASS@1: {correct}/{EXPECTED_COUNT} = "
            f"{result['Pass@1 (%)']}%",
            flush=True,
        )

        print("Verification: PASS", flush=True)

    print("\n" + "=" * 70)
    print("ALL AVAILABLE COMPLETION FILES EVALUATED")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
