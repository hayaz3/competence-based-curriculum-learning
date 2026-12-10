#step 3
#how to use: python -X utf8 V3_inspect_balance_of_filtered_non_english_code_dataset.py > V3_report_balance_inspection.txt

import json
import statistics
from collections import Counter, defaultdict

INPUT_FILE = "V3_codenet_exclude_non_english_code.jsonl"

LANGUAGES = ["C", "C++", "Java", "Python"]

problem_counts = defaultdict(Counter)
language_counts = Counter()
total = 0

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        problem = record["problem_id"]
        language = record["language"]

        problem_counts[problem][language] += 1
        language_counts[language] += 1
        total += 1

print("=" * 60)
print("1. CURRENT DATASET")
print("=" * 60)

print(f"Total solutions: {total:,}")
print(f"Total problems: {len(problem_counts):,}")

for lang, count in language_counts.items():
    print(f"{lang}: {count:,}")

unexpected = set(language_counts) - set(LANGUAGES)

if unexpected:
    raise ValueError(f"Unexpected language labels: {unexpected}")

print("\n" + "=" * 60)
print("2. MULTILINGUAL COVERAGE")
print("=" * 60)

coverage = Counter()
balanced_counts = {}
incomplete = {}

for problem, counts in problem_counts.items():
    present = sum(counts[lang] > 0 for lang in LANGUAGES)
    coverage[present] += 1

    if present == 4:
        balanced_counts[problem] = min(
            counts[lang] for lang in LANGUAGES
        )
    else:
        incomplete[problem] = [
            lang for lang in LANGUAGES
            if counts[lang] == 0
        ]

for n in range(1, 5):
    print(f"Problems with {n} language(s): {coverage[n]:,}")

print("\nIncomplete problems:")

for problem, missing in sorted(incomplete.items()):
    print(f"{problem}: missing {', '.join(missing)}")

print("\n" + "=" * 60)
print("3. PROJECTED REBALANCED DATASET")
print("=" * 60)

per_language = sum(balanced_counts.values())
balanced_total = per_language * 4

print(f"Retained problems: {len(balanced_counts):,}")
print(f"Removed problems: {len(incomplete):,}")
print(f"Solutions per language: {per_language:,}")
print(f"Total balanced solutions: {balanced_total:,}")
print(f"Solutions removed: {total - balanced_total:,}")
print(f"Retention rate: {balanced_total / total:.2%}")

print("\n" + "=" * 60)
print("4. BALANCED SOLUTIONS PER PROBLEM PER LANGUAGE")
print("=" * 60)

values = list(balanced_counts.values())

if not values:
    raise ValueError("No problems have all four languages.")

print(f"Minimum: {min(values):,}")
print(f"Maximum: {max(values):,}")
print(f"Mean: {statistics.mean(values):.2f}")
print(f"Median: {statistics.median(values):.2f}")

if len(values) >= 2:
    quartiles = statistics.quantiles(values, n=4)
    print(f"25th percentile: {quartiles[0]:.2f}")
    print(f"75th percentile: {quartiles[2]:.2f}")

print("\nDistribution:")

ranges = [
    (1, 1),
    (2, 5),
    (6, 10),
    (11, 20),
    (21, 50),
    (51, 100),
    (101, 200),
    (201, float("inf"))
]

for low, high in ranges:
    count = sum(low <= v <= high for v in values)
    label = f"{low}-{high}" if high != float("inf") else f"{low}+"
    print(f"{label:>10}: {count:>6,} problems")

print("\n" + "=" * 60)
print("5. POTENTIAL SAMPLING LIMITS")
print("=" * 60)

print(
    f"{'Cap':>6} | "
    f"{'Problems meeting cap':>20} | "
    f"{'Per language':>15} | "
    f"{'Total solutions':>15}"
)

for cap in [1, 2, 3, 5, 10, 15, 20, 25, 30, 50, 100]:
    meeting_cap = sum(v >= cap for v in values)
    retained = sum(min(v, cap) for v in values)

    print(
        f"{cap:>6} | "
        f"{meeting_cap:>20,} | "
        f"{retained:>15,} | "
        f"{retained * 4:>15,}"
    )

print("\nInspection completed. No dataset modifications made.")
