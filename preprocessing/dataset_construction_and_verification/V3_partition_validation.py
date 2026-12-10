
import json
import random
from pathlib import Path
from collections import defaultdict, Counter

# Configuration
BASE_DIR = Path(__file__).resolve().parent
SEED = 42
LANGUAGES = {"C", "C++", "Java", "Python"}

# Input files
TRAIN_FILE = BASE_DIR / "V3_codenet_train.jsonl"
VAL_FILE = BASE_DIR / "V3_codenet_validation.jsonl"

# Output files
TUNE_VAL_FILE = BASE_DIR / "V3_codenet_tune_val.jsonl"
TRAIN_VAL_FILE = BASE_DIR / "V3_codenet_train_val.jsonl"
REPORT_FILE = BASE_DIR / "V3_report_validation_partition.txt"

# Prevent accidental overwriting
for path in [TUNE_VAL_FILE, TRAIN_VAL_FILE, REPORT_FILE]:
    if path.exists():
        raise FileExistsError(f"Output already exists: {path.name}")


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, records):
    with path.open("x", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# Load existing datasets
train_records = load_jsonl(TRAIN_FILE)
val_records = load_jsonl(VAL_FILE)

train_ids = {r["problem_id"] for r in train_records}

# Group validation records by problem
val_groups = defaultdict(list)

for record in val_records:
    val_groups[record["problem_id"]].append(record)

val_ids = sorted(val_groups)

# Verify original datasets
if len(train_records) != 13740 or len(train_ids) != 1145:
    raise ValueError("Unexpected original training dataset size.")

if len(val_records) != 824 or len(val_ids) != 206:
    raise ValueError("Unexpected original validation dataset size.")

if train_ids & set(val_ids):
    raise ValueError("Original training and validation overlap.")

for problem_id, records in val_groups.items():
    counts = Counter(r["language"] for r in records)

    if counts != Counter({lang: 1 for lang in LANGUAGES}):
        raise ValueError(
            f"Invalid language distribution: {problem_id}: {counts}"
        )

# Random 50/50 problem-level partition
rng = random.Random(SEED)
rng.shuffle(val_ids)

midpoint = len(val_ids) // 2

tune_val_ids = set(val_ids[:midpoint])
train_val_ids = set(val_ids[midpoint:])

tune_val_records = [
    r for r in val_records
    if r["problem_id"] in tune_val_ids
]

train_val_records = [
    r for r in val_records
    if r["problem_id"] in train_val_ids
]

# Verify partition
tune_counts = Counter(r["language"] for r in tune_val_records)
train_counts = Counter(r["language"] for r in train_val_records)

expected_counts = Counter({lang: 103 for lang in LANGUAGES})

checks = {
    "Tuning validation has 103 problems":
        len(tune_val_ids) == 103,

    "Main validation has 103 problems":
        len(train_val_ids) == 103,

    "Tuning validation has 412 solutions":
        len(tune_val_records) == 412,

    "Main validation has 412 solutions":
        len(train_val_records) == 412,

    "Zero overlap between validation subsets":
        not (tune_val_ids & train_val_ids),

    "Zero overlap between tuning validation and training":
        not (tune_val_ids & train_ids),

    "Zero overlap between main validation and training":
        not (train_val_ids & train_ids),

    "All original validation problems accounted for":
        (tune_val_ids | train_val_ids) == set(val_groups),

    "All original validation solutions accounted for":
        len(tune_val_records) + len(train_val_records)
        == len(val_records),

    "Tuning validation balanced across languages":
        tune_counts == expected_counts,

    "Main validation balanced across languages":
        train_counts == expected_counts,
}

# Stop if any verification fails
if not all(checks.values()):
    for description, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {description}")

    raise RuntimeError("Partition verification failed.")

# Save new datasets
write_jsonl(TUNE_VAL_FILE, tune_val_records)
write_jsonl(TRAIN_VAL_FILE, train_val_records)

# Generate report
lines = [
    "V3 CODENET VALIDATION PARTITION",
    "=" * 65,
    f"Random seed: {SEED}",
    "Partition ratio: 50/50",
    "Partition unit: Problem",
    "",
    "SHARED TRAINING DATASET",
    f"File: {TRAIN_FILE.name}",
    f"Problems: {len(train_ids)}",
    f"Solutions: {len(train_records)}",
    "",
    "TUNING VALIDATION",
    f"File: {TUNE_VAL_FILE.name}",
    f"Problems: {len(tune_val_ids)}",
    f"Solutions: {len(tune_val_records)}",
]

for lang in sorted(LANGUAGES):
    lines.append(f"  {lang}: {tune_counts[lang]}")

lines.extend([
    "",
    "MAIN TRAINING VALIDATION",
    f"File: {TRAIN_VAL_FILE.name}",
    f"Problems: {len(train_val_ids)}",
    f"Solutions: {len(train_val_records)}",
])

for lang in sorted(LANGUAGES):
    lines.append(f"  {lang}: {train_counts[lang]}")

lines.extend(["", "VERIFICATION", "=" * 65])

for description, passed in checks.items():
    lines.append(f"{'PASS' if passed else 'FAIL'} | {description}")

lines.extend([
    "",
    f"Checks passed: {sum(checks.values())}/{len(checks)}",
    "Original datasets unchanged.",
    "Partition completed successfully.",
])

report = "\n".join(lines)

with REPORT_FILE.open("x", encoding="utf-8") as f:
    f.write(report + "\n")

print(report)
