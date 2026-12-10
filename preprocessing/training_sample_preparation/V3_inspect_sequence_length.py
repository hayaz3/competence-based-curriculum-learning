import json
import math
import unicodedata
from pathlib import Path
from collections import defaultdict
from statistics import mean, median
from tqdm import tqdm

from V3_sample_preparation import (
    load_tokenizer,
    prepare_sample,
    IGNORE_INDEX,
)

DATASET_DIR = Path("/workspace/datasets/codenet")

DATASETS = {
    "Training": DATASET_DIR / "V3_codenet_train.jsonl",
    "Tuning Validation": DATASET_DIR / "V3_codenet_tune_val.jsonl",
}

EXPECTED_COUNTS = {
    "Training": 13740,
    "Tuning Validation": 412,
}

LANGUAGES = ["C", "C++", "Java", "Python"]

MAX_SEQUENCE_LENGTH = 4096

REPORT_PATH = Path(
    "/workspace/scripts/V3_report_sequence_lengths.txt"
)


def percentile(values, p):
    """Calculate percentile using linear interpolation."""

    values = sorted(values)

    position = (len(values) - 1) * p / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    return (
        values[lower]
        + (values[upper] - values[lower])
        * (position - lower)
    )


def report_statistics(name, lengths):

    if not lengths:
        return [f"\n{name}: No valid samples"]

    exceeded = sum(
        length > MAX_SEQUENCE_LENGTH
        for length in lengths
    )

    return [
        f"\n{name}",
        "-" * 60,
        f"Samples:              {len(lengths)}",
        f"Minimum:              {min(lengths)}",
        f"Maximum:              {max(lengths)}",
        f"Mean:                 {mean(lengths):.2f}",
        f"Median:               {median(lengths):.2f}",
        f"90th percentile:      {percentile(lengths, 90):.2f}",
        f"95th percentile:      {percentile(lengths, 95):.2f}",
        f"99th percentile:      {percentile(lengths, 99):.2f}",
        f"Within 4096 tokens:    {len(lengths) - exceeded}",
        f"Exceeding 4096 tokens: {exceeded}",
        f"Percentage exceeding: {100 * exceeded / len(lengths):.4f}%",
    ]


tokenizer = load_tokenizer()

report = [
    "V3 SEQUENCE LENGTH INSPECTION",
    "=" * 60,
    f"Maximum sequence length: {MAX_SEQUENCE_LENGTH}",
    "Tokenization: Independent prompt and response",
    "Source-code validation: Exact or NFC-equivalent match",
]

total_processed = 0
total_errors = 0
total_exceeded = 0
total_exact_matches = 0
total_canonical_matches = 0
total_expected = sum(EXPECTED_COUNTS.values())

all_record_counts_correct = True

for dataset_name, dataset_path in DATASETS.items():

    print(f"\nInspecting {dataset_name}...")

    lengths = []
    language_lengths = defaultdict(list)

    exceeded_samples = []
    errors = []

    exact_matches = 0
    canonical_matches = []

    records_seen = 0

    with dataset_path.open(encoding="utf-8") as f:

        for line in tqdm(
            f,
            total=EXPECTED_COUNTS[dataset_name],
            desc=dataset_name,
        ):

            records_seen += 1
            record = {}

            try:
                record = json.loads(line)

                sample = prepare_sample(record, tokenizer)

                input_ids = sample["input_ids"]
                labels = sample["labels"]
                attention_mask = sample["attention_mask"]
                prompt_length = sample["prompt_length"]

                # Verify input and label alignment.
                assert len(input_ids) == len(labels)
                assert len(input_ids) == len(attention_mask)
                assert len(input_ids) == sample["sequence_length"]

                # Verify that the entire prompt is masked.
                assert all(
                    label == IGNORE_INDEX
                    for label in labels[:prompt_length]
                )

                # Extract tokens contributing to loss.
                target_ids = [
                    label for label in labels
                    if label != IGNORE_INDEX
                ]

                assert len(target_ids) == sample["target_length"]
                assert len(target_ids) > 1

                # Verify that EOS contributes to loss.
                assert target_ids[-1] == tokenizer.eos_token_id

                # Decode the supervised source-code tokens.
                decoded_code = tokenizer.decode(
                    target_ids[:-1],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )

                original_code = record["code"]

                # Verify source-code preservation.
                if decoded_code == original_code:

                    match_type = "exact"

                elif (
                    unicodedata.normalize("NFC", decoded_code)
                    == unicodedata.normalize("NFC", original_code)
                ):

                    match_type = "canonical_equivalent"

                else:

                    raise AssertionError(
                        "Decoded source code differs from original "
                        "source code after NFC normalization."
                    )

                # Verify that unmasked labels match input tokens.
                assert all(
                    label == IGNORE_INDEX or label == token
                    for token, label in zip(input_ids, labels)
                )

                # Record source-code validation outcome.
                if match_type == "exact":

                    exact_matches += 1

                else:

                    canonical_matches.append({
                        "problem_id": sample["problem_id"],
                        "submission_id": sample["submission_id"],
                        "language": sample["language"],
                        "original_characters": len(original_code),
                        "decoded_characters": len(decoded_code),
                    })

                # Record sequence length.
                length = sample["sequence_length"]

                lengths.append(length)
                language_lengths[sample["language"]].append(length)

                if length > MAX_SEQUENCE_LENGTH:
                    exceeded_samples.append({
                        "problem_id": sample["problem_id"],
                        "submission_id": sample["submission_id"],
                        "language": sample["language"],
                        "sequence_length": length,
                        "prompt_length": prompt_length,
                        "target_length": sample["target_length"],
                    })

            except Exception as error:

                errors.append({
                    "line": records_seen,
                    "problem_id": record.get("problem_id", "Unknown"),
                    "submission_id": record.get("submission_id", "Unknown"),
                    "language": record.get("language", "Unknown"),
                    "error": repr(error),
                })

    total_processed += len(lengths)
    total_errors += len(errors)
    total_exceeded += len(exceeded_samples)
    total_exact_matches += exact_matches
    total_canonical_matches += len(canonical_matches)

    record_count_correct = (
        records_seen == EXPECTED_COUNTS[dataset_name]
    )

    all_record_counts_correct &= record_count_correct

    report.extend([
        "",
        "=" * 60,
        dataset_name.upper(),
        "=" * 60,
        f"Expected samples: {EXPECTED_COUNTS[dataset_name]}",
        f"Records read: {records_seen}",
        f"Successfully inspected: {len(lengths)}",
        f"Preparation or validation errors: {len(errors)}",
        f"Exact source-code matches: {exact_matches}",
        f"Canonically equivalent matches: {len(canonical_matches)}",
        f"Expected record count: "
        f"{'PASS' if record_count_correct else 'FAIL'}",
    ])

    # Overall statistics.
    report.extend(report_statistics("OVERALL", lengths))

    # Per-language statistics.
    for language in LANGUAGES:
        report.extend(
            report_statistics(
                language,
                language_lengths[language],
            )
        )

    # Report canonically equivalent source-code matches.
    report.extend([
        "",
        "CANONICALLY EQUIVALENT SOURCE-CODE MATCHES",
        "-" * 60,
    ])

    if canonical_matches:

        for sample in canonical_matches:

            report.append(
                f"{sample['problem_id']} | "
                f"{sample['submission_id']} | "
                f"{sample['language']} | "
                f"Original characters: "
                f"{sample['original_characters']} | "
                f"Decoded characters: "
                f"{sample['decoded_characters']} | "
                f"NFC equivalence: PASS"
            )

    else:
        report.append("None")

    # Report all samples exceeding the limit.
    report.extend([
        "",
        "SAMPLES EXCEEDING 4096 TOKENS",
        "-" * 60,
    ])

    if exceeded_samples:

        for sample in sorted(
            exceeded_samples,
            key=lambda x: x["sequence_length"],
            reverse=True,
        ):

            report.append(
                f"{sample['problem_id']} | "
                f"{sample['submission_id']} | "
                f"{sample['language']} | "
                f"Total: {sample['sequence_length']} | "
                f"Prompt: {sample['prompt_length']} | "
                f"Target: {sample['target_length']}"
            )

    else:
        report.append("None")

    # Report all preparation and validation errors.
    report.extend([
        "",
        "SAMPLE PREPARATION AND VALIDATION ERRORS",
        "-" * 60,
    ])

    if errors:

        for error in errors:
            report.append(
                f"Line {error['line']} | "
                f"{error['problem_id']} | "
                f"{error['submission_id']} | "
                f"{error['language']} | "
                f"{error['error']}"
            )

    else:
        report.append("None")


complete_inspection = (
    total_processed == total_expected
    and total_errors == 0
    and all_record_counts_correct
    and total_exact_matches + total_canonical_matches
        == total_processed
)

report.extend([
    "",
    "=" * 60,
    "FINAL INSPECTION SUMMARY",
    "=" * 60,
    f"Total expected samples: {total_expected}",
    f"Successfully inspected: {total_processed}",
    f"Preparation or validation errors: {total_errors}",
    f"Exact source-code matches: {total_exact_matches}",
    f"Canonically equivalent matches: {total_canonical_matches}",
    f"Samples exceeding 4096 tokens: {total_exceeded}",
    f"Complete inspection: "
    f"{'PASS' if complete_inspection else 'FAIL'}",
    f"4096-token limit sufficient: "
    f"{'UNDETERMINED' if not complete_inspection else 'YES' if total_exceeded == 0 else 'NO'}",
    "Original datasets modified: NO",
])

report_text = "\n".join(report)

REPORT_PATH.write_text(report_text, encoding="utf-8")

print("\n" + report_text)
print(f"\nReport saved to: {REPORT_PATH}")