import json
from pathlib import Path
from collections import Counter, defaultdict

DATASET_DIR = Path("/workspace/datasets/codenet")
DESC_DIR = DATASET_DIR / "problem_descriptions"

DATASETS = {
    "Training": {
        "file": "V3_codenet_train.jsonl",
        "problems": 1145,
        "solutions": 13740,
        "per_language_per_problem": 3,
    },
    "Tuning Validation": {
        "file": "V3_codenet_tune_val.jsonl",
        "problems": 103,
        "solutions": 412,
        "per_language_per_problem": 1,
    },
}

LANGUAGES = {"C", "C++", "Java", "Python"}

checks = []
dataset_ids = {}


def check(label, condition):
    checks.append(bool(condition))
    print(f"{label}: {'PASS' if condition else 'FAIL'}")


for name, config in DATASETS.items():

    print(f"\n{name.upper()}")
    print("=" * 60)

    path = DATASET_DIR / config["file"]

    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    problem_ids = {r["problem_id"] for r in records}
    dataset_ids[name] = problem_ids

    language_counts = Counter(r["language"] for r in records)

    problem_language_counts = defaultdict(Counter)

    for r in records:
        problem_language_counts[r["problem_id"]][r["language"]] += 1

    empty_code = [
        r["submission_id"]
        for r in records
        if not r["code"].strip()
    ]

    submission_ids = {r["submission_id"] for r in records}

    print(f"Total solutions: {len(records)}")
    print(f"Unique problems: {len(problem_ids)}")

    print("\nLanguage distribution:")
    for language, count in sorted(language_counts.items()):
        print(f"  {language}: {count}")

    print("\nValidation checks:")

    check(
        "Expected solution count",
        len(records) == config["solutions"]
    )

    check(
        "Expected problem count",
        len(problem_ids) == config["problems"]
    )

    check(
        "Correct languages",
        set(language_counts) == LANGUAGES
    )

    check(
        "Equal language representation",
        len(set(language_counts.values())) == 1
    )

    check(
        "Exact per-problem language balance",
        all(
            set(counts) == LANGUAGES
            and all(
                count == config["per_language_per_problem"]
                for count in counts.values()
            )
            for counts in problem_language_counts.values()
        )
    )

    check(
        "No duplicate submission IDs",
        len(submission_ids) == len(records)
    )

    check("No empty source code", not empty_code)


print("\nDATASET SEPARATION")
print("=" * 60)

overlap = (
    dataset_ids["Training"]
    & dataset_ids["Tuning Validation"]
)

print(f"Overlapping problems: {len(overlap)}")
check("Problem-level separation", not overlap)


print("\nPROBLEM DESCRIPTIONS")
print("=" * 60)

required_ids = set.union(*dataset_ids.values())

description_files = list(DESC_DIR.glob("*.html"))
available_ids = {path.stem for path in description_files}

missing = required_ids - available_ids
extra = available_ids - required_ids

empty = []
unreadable = []

for pid in sorted(required_ids & available_ids):
    path = DESC_DIR / f"{pid}.html"

    try:
        content = path.read_text(encoding="utf-8")

        if not content.strip():
            empty.append(pid)

    except (OSError, UnicodeError):
        unreadable.append(pid)

print(f"Total uploaded descriptions: {len(description_files)}")
print(f"Required for tuning: {len(required_ids)}")
print(f"Missing descriptions: {len(missing)}")
print(f"Empty descriptions: {len(empty)}")
print(f"Unreadable descriptions: {len(unreadable)}")
print(f"Additional descriptions: {len(extra)}")

if missing:
    print("Missing IDs:", sorted(missing))

if empty:
    print("Empty IDs:", empty)

if unreadable:
    print("Unreadable IDs:", unreadable)

check("All required descriptions present", not missing)
check("No empty description files", not empty)
check("All required descriptions readable", not unreadable)
check("Expected total uploaded descriptions", len(description_files) == 1351)


print("\nFINAL VERIFICATION")
print("=" * 60)

print(f"Checks passed: {sum(checks)}/{len(checks)}")
print(f"Overall status: {'PASS' if all(checks) else 'FAIL'}")