
import csv
import json
from collections import Counter
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

INPUT = Path("dataset/codenet_filtered.jsonl")
REPORT = Path("dataset/codenet_language_report.csv")
OUTPUT = Path("dataset/codenet_english.jsonl")

# Manual review of the 22 uncertain problems.
# The two problems checked separately were p02743 and p03752.
MANUAL_ENGLISH = {
    "p00000",
    "p00006",
    "p00019",
    "p00743",
    "p02388",
    "p02392",
    "p02468",
    "p02470",
    "p02560",
    "p02566",
    "p02657",
    "p02713",
    "p02743",
    "p03752",
}

MANUAL_NON_ENGLISH = {
    "p01694",
    "p01695",
    "p01696",
    "p01698",
    "p01803",
    "p02190",
    "p02191",
    "p02197",
}


def load_language_decisions():
    decisions = {}

    with REPORT.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            problem_id = row["problem_id"]
            classification = row["classification"]

            if problem_id in decisions:
                raise ValueError(
                    f"Duplicate problem in report: {problem_id}"
                )

            decisions[problem_id] = classification

    # Ensure manual corrections match the uncertain cases.
    manual_ids = MANUAL_ENGLISH | MANUAL_NON_ENGLISH

    if MANUAL_ENGLISH & MANUAL_NON_ENGLISH:
        raise ValueError(
            "A problem appears in both manual lists."
        )

    uncertain_ids = {
        pid
        for pid, classification in decisions.items()
        if classification == "UNCERTAIN"
    }

    if manual_ids != uncertain_ids:
        raise ValueError(
            "Manual corrections do not match the "
            "UNCERTAIN problems in the report.\n"
            f"Missing corrections: "
            f"{sorted(uncertain_ids - manual_ids)}\n"
            f"Unexpected corrections: "
            f"{sorted(manual_ids - uncertain_ids)}"
        )

    for pid in MANUAL_ENGLISH:
        decisions[pid] = "ENGLISH"

    for pid in MANUAL_NON_ENGLISH:
        decisions[pid] = "NON_ENGLISH"

    if any(
        value not in {"ENGLISH", "NON_ENGLISH"}
        for value in decisions.values()
    ):
        raise ValueError(
            "Some problems have unresolved classifications."
        )

    return decisions


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}\n"
            "Move or rename it before running again."
        )

    decisions = load_language_decisions()

    classification_counts = Counter(decisions.values())

    print("Language decisions:")
    print(
        f"  English problems: "
        f"{classification_counts['ENGLISH']:,}"
    )
    print(
        f"  Non-English problems: "
        f"{classification_counts['NON_ENGLISH']:,}"
    )

    kept_records = 0
    excluded_records = 0

    kept_by_language = Counter()
    excluded_by_language = Counter()

    seen_problem_ids = set()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation: never overwrite an existing file.
    with INPUT.open("r", encoding="utf-8") as source, \
         OUTPUT.open("x", encoding="utf-8") as destination:

        for line_number, line in enumerate(source, start=1):
            record = json.loads(line)

            problem_id = record["problem_id"]
            language = record["language"]

            if problem_id not in decisions:
                raise ValueError(
                    f"Problem {problem_id} on line "
                    f"{line_number} is missing from the report."
                )

            seen_problem_ids.add(problem_id)

            if decisions[problem_id] == "ENGLISH":
                destination.write(line)
                kept_records += 1
                kept_by_language[language] += 1
            else:
                excluded_records += 1
                excluded_by_language[language] += 1

    # Verify that the report matches the input dataset.
    if seen_problem_ids != set(decisions):
        raise ValueError(
            "The problem IDs in the input and language "
            "report do not match.\n"
            f"Missing from input: "
            f"{sorted(set(decisions) - seen_problem_ids)}"
        )

    if len(set(kept_by_language.values())) != 1:
        raise ValueError(
            "Kept records are not balanced across languages."
        )

    print("\nFILTERING RESULTS")
    print("-" * 45)

    print(f"Input records: {kept_records + excluded_records:,}")
    print(f"Kept records: {kept_records:,}")
    print(f"Excluded records: {excluded_records:,}")

    print(
        f"\nUnique problems kept: "
        f"{classification_counts['ENGLISH']:,}"
    )
    print(
        f"Unique problems excluded: "
        f"{classification_counts['NON_ENGLISH']:,}"
    )

    print("\nKept records by programming language:")
    for language in sorted(kept_by_language):
        print(f"  {language}: {kept_by_language[language]:,}")

    print("\nExcluded records by programming language:")
    for language in sorted(excluded_by_language):
        print(f"  {language}: {excluded_by_language[language]:,}")

    print(f"\nOutput saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
