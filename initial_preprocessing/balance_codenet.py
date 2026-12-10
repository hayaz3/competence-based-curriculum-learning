
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

INPUT_JSONL = Path("dataset/codenet_english.jsonl")
INPUT_CSV = Path("dataset/codenet_token_lengths.csv")
OUTPUT_JSONL = Path("dataset/Original_codenet_balanced.jsonl")

MAX_TOKENS = 2048
SEED = 42
LANGUAGES = ("C", "C++", "Java", "Python")

EXPECTED_INPUT = 541_520
EXPECTED_PROBLEMS = 1_407
EXPECTED_OUTPUT = 530_036

def key_of(record):
    return (
        str(record["problem_id"]),
        str(record["language"]),
        str(record["submission_id"]),
    )


def main():
    # Refuse to overwrite an existing output.
    if OUTPUT_JSONL.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_JSONL}"
        )

    # 1. Load token lengths and verify unique identifiers.
    lengths = {}

    with INPUT_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "problem_id", "language",
            "submission_id", "token_length"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing required columns.")

        for row in reader:
            key = key_of(row)

            if key in lengths:
                raise ValueError(f"Duplicate CSV identifier: {key}")

            if key[1] not in LANGUAGES:
                raise ValueError(f"Unexpected language: {key}")

            length = int(row["token_length"])

            if length <= 0:
                raise ValueError(f"Invalid token length: {key}")

            lengths[key] = length

    if len(lengths) != EXPECTED_INPUT:
        raise ValueError(
            f"Unexpected CSV count: {len(lengths):,}"
        )

    # 2. Read JSONL and verify exact identifier matching.
    # Keep original lines to preserve records unchanged.
    records = {}
    eligible = defaultdict(lambda: defaultdict(list))
    seen_problems = set()

    with INPUT_JSONL.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            record = json.loads(line)
            key = key_of(record)

            if key in records:
                raise ValueError(
                    f"Duplicate JSONL identifier: {key}"
                )

            if key not in lengths:
                raise ValueError(
                    f"JSONL identifier missing from CSV: {key}"
                )

            records[key] = line
            seen_problems.add(key[0])

            if lengths[key] <= MAX_TOKENS:
                eligible[key[0]][key[1]].append(key)

    if len(records) != EXPECTED_INPUT:
        raise ValueError(
            f"Unexpected JSONL count: {len(records):,}"
        )

    if set(records) != set(lengths):
        missing = set(lengths) - set(records)
        raise ValueError(
            f"{len(missing):,} CSV identifiers missing from JSONL."
        )

    print("INPUT VALIDATION PASSED")
    print(f"Matched records: {len(records):,}")
    print(f"Original problems: {len(seen_problems):,}")

    # 3. Select balanced solutions per problem.
    rng = random.Random(SEED)
    selected = set()
    selected_counts = {}

    for problem_id in sorted(seen_problems):
        groups = eligible[problem_id]

        minimum = min(
            len(groups[language]) for language in LANGUAGES
        )

        if minimum == 0:
            continue

        selected_counts[problem_id] = minimum

        for language in LANGUAGES:
            candidates = sorted(groups[language])

            chosen = rng.sample(candidates, minimum)
            selected.update(chosen)

    # 4. Validate expected totals before writing.
    if len(selected_counts) != EXPECTED_PROBLEMS:
        raise ValueError(
            f"Unexpected problem count: {len(selected_counts):,}"
        )

    if len(selected) != EXPECTED_OUTPUT:
        raise ValueError(
            f"Unexpected selected count: {len(selected):,}"
        )

    per_language = Counter(key[1] for key in selected)

    if len(set(per_language.values())) != 1:
        raise ValueError("Language totals are not balanced.")

    for problem_id, minimum in selected_counts.items():
        for language in LANGUAGES:
            count = sum(
                key in selected
                for key in eligible[problem_id][language]
            )
            if count != minimum:
                raise ValueError(
                    f"Imbalance: {problem_id}, {language}"
                )

    if any(lengths[key] > MAX_TOKENS for key in selected):
        raise ValueError("Overlength sample was selected.")

    # 5. Write selected original lines in original order.
    # Exclusive creation prevents overwriting.
    written = 0

    with OUTPUT_JSONL.open("x", encoding="utf-8") as out:
        with INPUT_JSONL.open("r", encoding="utf-8") as inp:
            for line in inp:
                record = json.loads(line)
                key = key_of(record)

                if key in selected:
                    out.write(line if line.endswith("\n") else line + "\n")
                    written += 1

    if written != EXPECTED_OUTPUT:
        raise RuntimeError(
            f"Unexpected written count: {written:,}"
        )

    print("\nFINAL BALANCED DATASET")
    print("-" * 45)
    print(f"Problems: {len(selected_counts):,}")
    print(f"Total solutions: {written:,}")
    print(f"Maximum token length: {MAX_TOKENS:,}")
    print(f"Random seed: {SEED}")

    print("\nSOLUTIONS BY LANGUAGE")
    for language in LANGUAGES:
        print(f"  {language}: {per_language[language]:,}")

    print("\nDATA RETENTION")
    print(f"  Original: {len(records):,}")
    print(f"  Retained: {written:,}")
    print(f"  Removed: {len(records) - written:,}")
    print(f"  Retention: {written / len(records):.2%}")

    print(f"\nSaved to: {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
