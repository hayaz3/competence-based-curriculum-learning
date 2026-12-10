import json
from pathlib import Path
from difflib import SequenceMatcher

from V3_sample_preparation import (
    load_tokenizer,
    build_messages,
    prepare_sample,
    IGNORE_INDEX,
)

DATASET_PATH = Path(
    "/workspace/datasets/codenet/V3_codenet_train.jsonl"
)

SELECTED_IDS = [
    "s967368213",
    "s222725808",
    "s522987698",
    "s860203088",
]

tokenizer = load_tokenizer()

records = {}

with DATASET_PATH.open(encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)

        if record["submission_id"] in SELECTED_IDS:
            records[record["submission_id"]] = record

assert set(records) == set(SELECTED_IDS)


for submission_id in SELECTED_IDS:

    record = records[submission_id]
    messages = build_messages(record)

    print("\n" + "=" * 70)
    print("Submission:", submission_id)
    print("Problem:", record["problem_id"])
    print("Language:", record["language"])
    print("=" * 70)

    print("\nSOURCE CODE BOUNDARIES")
    print("First 150 characters:", repr(record["code"][:150]))
    print("Last 150 characters:", repr(record["code"][-150:]))

    # Inspect formatted text before tokenization.
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    print("\nTEXT-LEVEL COMPARISON")
    print("Prompt is exact text prefix:",
          full_text.startswith(prompt_text))

    print("Prompt ending:", repr(prompt_text[-80:]))

    print(
        "Full text around response boundary:",
        repr(full_text[len(prompt_text)-80:len(prompt_text)+150])
    )

    # Inspect tokenization.
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )

    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
    )

    print("\nTOKEN-LEVEL COMPARISON")
    print("Prompt length:", len(prompt_ids))
    print("Complete sequence length:", len(full_ids))

    prefix_matches = (
        full_ids[:len(prompt_ids)] == prompt_ids
    )

    print("Prompt is exact token prefix:", prefix_matches)

    if not prefix_matches:

        mismatch = next(
            (
                i for i, (a, b) in enumerate(
                    zip(prompt_ids, full_ids)
                )
                if a != b
            ),
            min(len(prompt_ids), len(full_ids)),
        )

        print("First mismatching token position:", mismatch)

        start = max(0, mismatch - 5)
        end = mismatch + 8

        print("\nSeparately tokenized prompt:")
        for i in range(start, min(end, len(prompt_ids))):
            token = prompt_ids[i]
            print(i, token, repr(tokenizer.decode([token])))

        print("\nComplete conversation:")
        for i in range(start, min(end, len(full_ids))):
            token = full_ids[i]
            print(i, token, repr(tokenizer.decode([token])))

    # Run existing sample preparation.
    print("\nSAMPLE PREPARATION")

    try:
        sample = prepare_sample(record, tokenizer)

    except Exception as error:
        print("Preparation failed:", repr(error))
        continue

    print("Preparation successful")

    target_ids = [
        label for label in sample["labels"]
        if label != IGNORE_INDEX
    ]

    decoded_code = tokenizer.decode(
        target_ids[:-1],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    # Repeat the original inspection checks individually.
    checks = {
        "Input and label lengths match":
            len(sample["input_ids"]) == len(sample["labels"]),

        "Input and attention mask lengths match":
            len(sample["input_ids"]) == len(sample["attention_mask"]),

        "Sequence length correct":
            len(sample["input_ids"]) == sample["sequence_length"],

        "Entire prompt masked":
            all(
                label == IGNORE_INDEX
                for label in sample["labels"][:sample["prompt_length"]]
            ),

        "Target length correct":
            len(target_ids) == sample["target_length"],

        "Nonempty target":
            len(target_ids) > 1,

        "Response EOS included":
            bool(target_ids)
            and target_ids[-1] == tokenizer.eos_token_id,

        "Complete original source code preserved":
            decoded_code == record["code"],

        "Target labels match input tokens":
            all(
                label == IGNORE_INDEX or label == token
                for token, label in zip(
                    sample["input_ids"], sample["labels"]
                )
            ),
    }

    print("\nINDIVIDUAL VALIDATION CHECKS")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    if decoded_code != record["code"]:

        print("\nSOURCE CODE DIFFERENCES")
        print("Original character count:", len(record["code"]))
        print("Decoded character count:", len(decoded_code))

        matcher = SequenceMatcher(
            None,
            record["code"],
            decoded_code,
            autojunk=False,
        )

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():

            if tag != "equal":
                print(f"\nDifference type: {tag}")
                print(f"Original positions: {i1}:{i2}")
                print(f"Decoded positions: {j1}:{j2}")
                print("Original:", repr(record["code"][i1:i2]))
                print("Decoded:", repr(decoded_code[j1:j2]))


print("\nDiagnostic inspection complete.")