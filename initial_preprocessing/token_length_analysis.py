
import csv
import json
from pathlib import Path
from collections import Counter
from functools import lru_cache

from markdownify import markdownify
from transformers import AutoTokenizer

DATASET = Path("dataset/codenet_english.jsonl")
DESCRIPTIONS = Path(
    r"C:\Users\Haya\Desktop\Project_CodeNet\problem_descriptions"
)
OUTPUT = Path("dataset/codenet_token_lengths.csv")

TOKENIZER_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

SYSTEM_MESSAGE = "You are an expert programmer."

USER_TEMPLATE = (
    "Solve the following programming problem in {language}. "
    "Return only the source code, without Markdown fences "
    "or explanations.\n\n"
    "Problem:\n{description}"
)

print("Loading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


@lru_cache(maxsize=None)
def load_description(problem_id):
    path = DESCRIPTIONS / f"{problem_id}.html"

    if not path.is_file():
        raise FileNotFoundError(path)

    raw_html = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    description = markdownify(
        raw_html,
        heading_style="ATX",
        strip=["script", "style"]
    ).strip()

    if not description:
        raise ValueError(
            f"Empty converted description: {problem_id}"
        )

    return description


def count_tokens(record):
    description = load_description(record["problem_id"])

    messages = [
        {
            "role": "system",
            "content": SYSTEM_MESSAGE
        },
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                language=record["language"],
                description=description
            )
        },
        {
            "role": "assistant",
            "content": record["code"]
        }
    ]

    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False
    )

    # Compatibility with Transformers versions that
    # return a dictionary instead of a token list.
    if isinstance(tokens, dict):
        tokens = tokens["input_ids"]

    return len(tokens)


# Refuse to overwrite an existing analysis.
if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. "
        "Rename or remove it before rerunning."
    )

print("Analyzing samples...", flush=True)

total = 0
language_counts = Counter()
max_lengths = {}

with DATASET.open("r", encoding="utf-8") as source, \
     OUTPUT.open("x", encoding="utf-8", newline="") as destination:

    writer = csv.writer(destination)

    writer.writerow([
        "problem_id",
        "language",
        "submission_id",
        "token_length"
    ])

    for line in source:
        record = json.loads(line)

        length = count_tokens(record)

        writer.writerow([
            record["problem_id"],
            record["language"],
            record["submission_id"],
            length
        ])

        total += 1
        language = record["language"]

        language_counts[language] += 1

        if language not in max_lengths:
            max_lengths[language] = length
        else:
            max_lengths[language] = max(
                max_lengths[language],
                length
            )

        if total % 10000 == 0:
            print(
                f"Processed {total:,} samples...",
                flush=True
            )

print("\nANALYSIS COMPLETE")
print(f"Total samples: {total:,}")
print(f"Unique descriptions: {load_description.cache_info().currsize}")

print("\nSamples by language:")
for language, count in sorted(language_counts.items()):
    print(f"  {language}: {count:,}")

print("\nMaximum token length by language:")
for language, length in sorted(max_lengths.items()):
    print(f"  {language}: {length:,}")

print(f"\nSaved results to: {OUTPUT}")
