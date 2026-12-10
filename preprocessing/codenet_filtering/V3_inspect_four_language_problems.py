#step 5
#how to use: python -X utf8 V3_inspect_four_language_problems.py > V3_report_inspect_four_language_problems.txt
import json
from collections import Counter, defaultdict

INPUT_FILE = "V3_codenet_complete_problems.jsonl"

LANGUAGES = ["C", "C++", "Java", "Python"]

problem_counts = defaultdict(Counter)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)

        problem_counts[record["problem_id"]][
            record["language"]
        ] += 1

# Maximum selectable solutions per language for each problem
minimum_counts = [
    min(counts[lang] for lang in LANGUAGES)
    for counts in problem_counts.values()
]

print(f"Total problems: {len(problem_counts):,}\n")

print(
    f"{'Solutions per problem per language':>35} | "
    f"{'Eligible problems':>17}"
)

print("-" * 56)

for n in range(1, max(minimum_counts) + 1):
    eligible = sum(count >= n for count in minimum_counts)

    print(f"{n:>35,} | {eligible:>17,}")
