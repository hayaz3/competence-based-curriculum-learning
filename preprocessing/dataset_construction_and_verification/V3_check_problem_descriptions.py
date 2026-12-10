import json
from pathlib import Path
from collections import defaultdict

DATASET_DIR = Path(r"E:\CurrLearning V3\Datasets\Codenet")
DESC_DIR = Path(r"D:\Curr Learning V1 and V2\Final Problem Desc")

DATASET_FILES = [
    DATASET_DIR / "V3_codenet_train.jsonl",
    DATASET_DIR / "V3_codenet_tune_val.jsonl",
    DATASET_DIR / "V3_codenet_train_val.jsonl",
]

REPORT_PATH = DATASET_DIR / "V3_report_problem_descriptions.txt"

# Check paths.
assert DESC_DIR.is_dir(), f"Folder not found: {DESC_DIR}"

# Collect all required problem IDs.
required_ids = set()

for dataset_file in DATASET_FILES:
    with dataset_file.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            required_ids.add(record["problem_id"])

assert len(required_ids) == 1351, (
    f"Expected 1351 problems, found {len(required_ids)}"
)

# Collect available HTML descriptions.
description_files = defaultdict(list)

for path in DESC_DIR.rglob("*"):
    if path.is_file() and path.suffix.lower() == ".html":
        description_files[path.stem].append(path)

available_ids = set(description_files)

# Compare required and available problem IDs.
found = required_ids & available_ids
missing = required_ids - available_ids
extra = available_ids - required_ids

duplicates = {
    pid: paths
    for pid, paths in description_files.items()
    if len(paths) > 1
}

# Generate report.
lines = [
    "V3 PROBLEM DESCRIPTION COVERAGE",
    "=" * 60,
    "",
    f"Required problems:          {len(required_ids)}",
    f"Available description IDs:  {len(available_ids)}",
    f"Required descriptions found: {len(found)}",
    f"Missing descriptions:       {len(missing)}",
    f"Extra descriptions:         {len(extra)}",
    f"Duplicate description IDs:  {len(duplicates)}",
    f"Coverage:                   {100 * len(found) / len(required_ids):.4f}%",
    "",
    "MISSING PROBLEM DESCRIPTIONS",
    "-" * 60,
]

lines.extend(sorted(missing) if missing else ["None"])

lines.extend([
    "",
    "EXTRA PROBLEM DESCRIPTIONS",
    "-" * 60,
])

lines.extend(sorted(extra) if extra else ["None"])

lines.extend([
    "",
    "DUPLICATE PROBLEM DESCRIPTIONS",
    "-" * 60,
])

if duplicates:
    for pid, paths in sorted(duplicates.items()):
        lines.append(pid)
        for path in paths:
            lines.append(f"    {path}")
else:
    lines.append("None")

lines.extend([
    "",
    "=" * 60,
    "Coverage check: " + ("PASS" if not missing else "FAIL"),
])

report = "\n".join(lines)

REPORT_PATH.write_text(report, encoding="utf-8")

print("\n".join(lines[:12]))
print("Coverage check:", "PASS" if not missing else "FAIL")
print(f"\nFull report saved to: {REPORT_PATH}")