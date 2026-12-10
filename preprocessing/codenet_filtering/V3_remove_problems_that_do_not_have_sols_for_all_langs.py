# step 4
#how to use: python -X utf8 V3_remove_problems_that_do_not_have_sols_for_all_langs.py > V3_report_remove_problems.txt
import json
from collections import defaultdict, Counter

INPUT_FILE = "V3_codenet_exclude_non_english_code.jsonl"
OUTPUT_FILE = "V3_codenet_complete_problems.jsonl"

LANGUAGES = {"C", "C++", "Java", "Python"}

problem_languages = defaultdict(set)

# Identify problems represented in all four languages
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        problem_languages[record["problem_id"]].add(
            record["language"]
        )

complete_problems = {
    problem
    for problem, languages in problem_languages.items()
    if LANGUAGES.issubset(languages)
}

incomplete_problems = set(problem_languages) - complete_problems

# Create a new dataset excluding incomplete problems
retained = 0
removed = 0
language_counts = Counter()

with open(INPUT_FILE, "r", encoding="utf-8") as src, \
     open(OUTPUT_FILE, "x", encoding="utf-8") as dst:

    for line in src:
        record = json.loads(line)

        if record["problem_id"] in complete_problems:
            dst.write(line)
            retained += 1
            language_counts[record["language"]] += 1
        else:
            removed += 1

# Report
print("=" * 60)
print("REMOVAL OF INCOMPLETE PROBLEMS")
print("=" * 60)

print(f"Original problems: {len(problem_languages):,}")
print(f"Removed problems: {len(incomplete_problems):,}")
print(f"Retained problems: {len(complete_problems):,}")

print(f"\nOriginal solutions: {retained + removed:,}")
print(f"Removed solutions: {removed:,}")
print(f"Retained solutions: {retained:,}")

print("\nRemaining solutions per language:")

for lang in sorted(LANGUAGES):
    print(f"{lang}: {language_counts[lang]:,}")

print("\nRemoved problem IDs:")

for problem in sorted(incomplete_problems):
    print(problem)

print(f"\nNew dataset: {OUTPUT_FILE}")
print("Original dataset unchanged.")
