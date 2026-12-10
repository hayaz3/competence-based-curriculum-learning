
import json
from pathlib import Path
from collections import Counter
from bs4 import BeautifulSoup

INPUT = Path("dataset/codenet_final.jsonl")
OUTPUT = Path("dataset/codenet_filtered.jsonl")

DESCRIPTIONS = Path(
    r"C:\Users\Haya\Desktop\Project_CodeNet\problem_descriptions"
)

# Safety: never overwrite an existing output.
if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. No files were modified."
    )

# Step 1: Collect unique problem IDs.
problem_ids = set()

with INPUT.open("r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        problem_ids.add(record["problem_id"])

# Step 2: Identify problems with images or tables.
excluded = set()

for pid in sorted(problem_ids):
    path = DESCRIPTIONS / f"{pid}.html"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing description for {pid}: {path}"
        )

    html = path.read_text(
        encoding="utf-8", errors="replace"
    )
    soup = BeautifulSoup(html, "html.parser")

    if soup.find(["img", "table"]):
        excluded.add(pid)

eligible = problem_ids - excluded

# Verify expected counts before writing.
assert len(problem_ids) == 2596, (
    f"Expected 2596 problems, found {len(problem_ids)}"
)
assert len(excluded) == 598, (
    f"Expected 598 excluded problems, found {len(excluded)}"
)
assert len(eligible) == 1998

# Step 3: Write retained records to a NEW file.
original_count = 0
retained_count = 0
language_counts = Counter()
retained_problem_ids = set()

with INPUT.open("r", encoding="utf-8") as source, \
     OUTPUT.open("x", encoding="utf-8") as destination:

    for line in source:
        record = json.loads(line)
        original_count += 1

        if record["problem_id"] in eligible:
            destination.write(line)
            retained_count += 1
            language_counts[record["language"]] += 1
            retained_problem_ids.add(record["problem_id"])

# Step 4: Verify output.
assert retained_problem_ids == eligible
assert sum(language_counts.values()) == retained_count

print("FILTERING COMPLETE")
print(f"Original problems:       {len(problem_ids)}")
print(f"Excluded problems:       {len(excluded)}")
print(f"Retained problems:       {len(eligible)}")
print(f"Original solutions:      {original_count}")
print(f"Retained solutions:      {retained_count}")
print(f"Excluded solutions:      {original_count - retained_count}")

print("\nRetained solutions by language:")
for language, count in sorted(language_counts.items()):
    print(f"  {language}: {count}")

print(f"\nNew dataset: {OUTPUT}")
print(f"Original dataset unchanged: {INPUT}")
