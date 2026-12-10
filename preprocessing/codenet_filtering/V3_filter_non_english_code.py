# step 2
# How to use: python V3_filter_non_english_code.py
import json
import regex
from collections import Counter

INPUT_FILE = "Original_codenet_balanced.jsonl"
OUTPUT_FILE = "V3_codenet_exclude_non_english_code.jsonl"
REPORT_FILE = "V3_report_codenet_exclude_non_english_code.txt"

# Detect Chinese, Japanese and Korean writing systems
pattern = regex.compile(
    r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]"
)

original = Counter()
excluded = Counter()
retained = Counter()

original_problems = set()
excluded_problems = set()
retained_problems = set()

# Filter dataset
with open(INPUT_FILE, "r", encoding="utf-8") as fin, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as fout:

    for line in fin:
        record = json.loads(line)

        language = record["language"]
        problem_id = record["problem_id"]
        code = record["code"]

        original[language] += 1
        original_problems.add(problem_id)

        if pattern.search(code):
            excluded[language] += 1
            excluded_problems.add(problem_id)
            continue

        fout.write(line)

        retained[language] += 1
        retained_problems.add(problem_id)

# Generate report
report = [
    "=== V3 CODENET FILTERING REPORT ===",
    "",
    f"Input file:  {INPUT_FILE}",
    f"Output file: {OUTPUT_FILE}",
    "",
    "Filtering rule:",
    "Exclude solutions containing Han, Hiragana, "
    "Katakana or Hangul characters.",
    "No code modification.",
    "No dataset rebalancing.",
    "",
    "=== SOLUTION COUNTS BY LANGUAGE ===",
    ""
]

for language in sorted(original):
    percentage = 100 * excluded[language] / original[language]

    report.append(
        f"{language:12} | "
        f"Original: {original[language]:7,} | "
        f"Excluded: {excluded[language]:7,} | "
        f"Retained: {retained[language]:7,} | "
        f"Excluded: {percentage:.2f}%"
    )

total_original = sum(original.values())
total_excluded = sum(excluded.values())
total_retained = sum(retained.values())

report.extend([
    "",
    "=== OVERALL SOLUTION COUNTS ===",
    "",
    f"Original solutions:  {total_original:,}",
    f"Excluded solutions:  {total_excluded:,}",
    f"Retained solutions:  {total_retained:,}",
    f"Excluded percentage: {100 * total_excluded / total_original:.2f}%",
    f"Retained percentage: {100 * total_retained / total_original:.2f}%",
    "",
    "=== UNIQUE PROBLEM COUNTS ===",
    "",
    f"Original problems:       {len(original_problems):,}",
    f"Affected problems:       {len(excluded_problems):,}",
    f"Retained problems:       {len(retained_problems):,}",
    f"Completely lost problems: "
    f"{len(original_problems - retained_problems):,}",
    "",
    "=== VALIDATION ===",
    ""
])

assert total_original == total_excluded + total_retained

for language in original:
    assert original[language] == (
        excluded[language] + retained[language]
    )

report.append("Solution count consistency: PASS")
report.append("Per-language count consistency: PASS")

report_text = "\n".join(report)

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write(report_text)

print(report_text)

print("\nFiltering completed successfully.")
print(f"Dataset saved to: {OUTPUT_FILE}")
print(f"Report saved to:  {REPORT_FILE}")
