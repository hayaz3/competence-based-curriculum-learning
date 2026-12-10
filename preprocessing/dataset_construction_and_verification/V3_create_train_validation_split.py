#step 6
#how to use: python -X utf8 V3_create_train_validation_split.py > V3_report_train_validation_split.txt
import json
import random
from collections import defaultdict, Counter
from pathlib import Path

INPUT_FILE = "V3_codenet_complete_problems.jsonl"

TRAIN_FILE = "V3_codenet_train.jsonl"
VAL_FILE = "V3_codenet_validation.jsonl"

LANGUAGES = ["C", "C++", "Java", "Python"]

TRAIN_SOLUTIONS = 3
VAL_SOLUTIONS = 1
SEED = 42

rng = random.Random(SEED)

# Prevent overwriting existing datasets
for filename in [TRAIN_FILE, VAL_FILE]:
    if Path(filename).exists():
        raise FileExistsError(f"File already exists: {filename}")

# Group solutions by problem and language
problems = defaultdict(lambda: defaultdict(list))

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)

        problems[record["problem_id"]][
            record["language"]
        ].append(record)

# Split problem IDs
train_problems = []
val_problems = []

for problem_id in sorted(problems):
    counts = [
        len(problems[problem_id][lang])
        for lang in LANGUAGES
    ]

    if min(counts) >= TRAIN_SOLUTIONS:
        train_problems.append(problem_id)

    elif min(counts) >= VAL_SOLUTIONS:
        val_problems.append(problem_id)

    else:
        raise ValueError(
            f"Insufficient language coverage: {problem_id}"
        )

# Sample solutions
def sample_solutions(problem_ids, solutions_per_language):
    records = []

    for problem_id in problem_ids:
        for lang in LANGUAGES:
            selected = rng.sample(
                problems[problem_id][lang],
                solutions_per_language
            )

            records.extend(selected)

    rng.shuffle(records)

    return records


train_records = sample_solutions(
    train_problems,
    TRAIN_SOLUTIONS
)

val_records = sample_solutions(
    val_problems,
    VAL_SOLUTIONS
)

# Validate the constructed datasets
def validate(records, expected_problems, expected_count):
    counts = defaultdict(Counter)

    for record in records:
        counts[record["problem_id"]][
            record["language"]
        ] += 1

    return (
        set(counts) == set(expected_problems)
        and all(
            set(lang_counts) == set(LANGUAGES)
            and all(
                lang_counts[lang] == expected_count
                for lang in LANGUAGES
            )
            for lang_counts in counts.values()
        )
    )


checks = {
    "Training contains 1,145 unique problems":
        len(train_problems) == 1145,

    "Validation contains 206 unique problems":
        len(val_problems) == 206,

    "No problem overlap":
        not set(train_problems) & set(val_problems),

    "All original problems accounted for":
        set(train_problems) | set(val_problems) == set(problems),

    "Training: exactly 3 solutions per problem per language":
        validate(train_records, train_problems, 3),

    "Validation: exactly 1 solution per problem per language":
        validate(val_records, val_problems, 1),

    "Expected training size":
        len(train_records) == 13740,

    "Expected validation size":
        len(val_records) == 824
}

print("=" * 60)
print("VALIDATION CHECKS")
print("=" * 60)

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

if not all(checks.values()):
    raise ValueError(
        "Validation failed. No datasets were created."
    )

# Save new datasets
def save_jsonl(records, filename):
    with open(filename, "x", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


save_jsonl(train_records, TRAIN_FILE)
save_jsonl(val_records, VAL_FILE)

# Generate report
def report(name, records, problem_ids, filename):
    counts = Counter(
        record["language"] for record in records
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Unique problems: {len(problem_ids):,}")
    print(f"Total solutions: {len(records):,}")

    print("\nSolutions per language:")

    for lang in LANGUAGES:
        print(f"{lang}: {counts[lang]:,}")

    print(f"\nOutput file: {filename}")


report(
    "TRAINING DATASET",
    train_records,
    train_problems,
    TRAIN_FILE
)

report(
    "VALIDATION DATASET",
    val_records,
    val_problems,
    VAL_FILE
)

print("\n" + "=" * 60)
print("SPLIT COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Random seed: {SEED}")
print("Original dataset unchanged.")
