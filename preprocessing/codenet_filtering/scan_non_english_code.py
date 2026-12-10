# step 1
# How to use: python -X utf8 scan_non_english_code.py > non_english_report.txt
import json
import regex
from collections import Counter, defaultdict

INPUT_FILE = "Original_codenet_balanced.jsonl"

# Detect Chinese, Japanese and Korean writing systems
pattern = regex.compile(
    r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]"
)

total = Counter()
affected = Counter()
characters = Counter()
affected_problems = set()
examples = defaultdict(list)

with open(INPUT_FILE, encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)

        language = record["language"]
        code = record["code"]

        total[language] += 1

        matches = pattern.findall(code)

        if matches:
            affected[language] += 1
            characters.update(matches)
            affected_problems.add(record["problem_id"])

            if len(examples[language]) < 5:
                examples[language].append({
                    "problem_id": record["problem_id"],
                    "submission_id": record["submission_id"],
                    "lines": [
                        line for line in code.splitlines()
                        if pattern.search(line)
                    ][:5]
                })

print("\n=== DATASET SUMMARY ===")

for language in sorted(total):
    count = total[language]
    bad = affected[language]
    percentage = 100 * bad / count

    print(f"{language:12} | Total: {count:7,} | "
          f"Affected: {bad:7,} | {percentage:.2f}%")

n = sum(total.values())
a = sum(affected.values())

print(f"\nTotal solutions:     {n:,}")
print(f"Affected solutions:  {a:,}")
print(f"Affected percentage: {100 * a / n:.2f}%")
print(f"Unaffected solutions:{n - a:,}")
print(f"Affected problems:   {len(affected_problems):,}")

print("\n=== 30 MOST COMMON DETECTED CHARACTERS ===")

for char, count in characters.most_common(30):
    print(f"{char} | U+{ord(char):04X} | {count:,}")

print("\n=== EXAMPLES BY LANGUAGE ===")

for language in sorted(examples):
    print(f"\n--- {language} ---")

    for record in examples[language]:
        print(f"\nProblem: {record['problem_id']}")
        print(f"Submission: {record['submission_id']}")

        for line in record["lines"]:
            print(line)
