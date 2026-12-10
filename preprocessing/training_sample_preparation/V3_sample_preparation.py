from pathlib import Path
from functools import lru_cache

from markdownify import markdownify
from transformers import AutoTokenizer


MODEL_PATH = Path(
    "/workspace/models/Qwen2.5-Coder-3B-Instruct"
)

DESCRIPTION_DIR = Path(
    "/workspace/datasets/codenet/problem_descriptions"
)

SYSTEM_PROMPT = "You are an expert programmer."

IGNORE_INDEX = -100


def load_tokenizer():
    """Load the official tokenizer and chat template."""

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    if not tokenizer.chat_template:
        raise ValueError("Tokenizer has no chat template.")

    return tokenizer


@lru_cache(maxsize=1351)
def load_problem_description(problem_id):
    """Read HTML and convert it to Markdown."""

    path = DESCRIPTION_DIR / f"{problem_id}.html"

    html = path.read_text(encoding="utf-8")

    description = markdownify(html).strip()

    if not description:
        raise ValueError(
            f"Empty problem description: {problem_id}"
        )

    return description


def build_user_prompt(language, problem_description):
    """Construct the agreed V3 user prompt."""

    return (
        f"Solve the following programming problem in {language}.\n\n"
        "Write a complete, executable program that:\n"
        "- Reads input from standard input (stdin).\n"
        "- Writes output to standard output (stdout).\n"
        "- Follows the input and output specifications in the "
        "problem description exactly.\n\n"
        "Return only the source code, without Markdown fences "
        "or explanations.\n\n"
        f"Problem:\n{problem_description}"
    )


def build_messages(record):
    """Construct the complete training conversation."""

    description = load_problem_description(
        record["problem_id"]
    )

    code = record["code"]

    if not code.strip():
        raise ValueError(
            f"Empty source code: {record['submission_id']}"
        )

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": build_user_prompt(
                record["language"],
                description,
            ),
        },
        {
            "role": "assistant",
            "content": code,
        },
    ]


def prepare_sample(record, tokenizer):

    messages = build_messages(record)

    # Render the prompt using the official chat template.
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    # Render the complete conversation.
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    # Verify the prompt-response boundary at character level.
    if not full_text.startswith(prompt_text):
        raise ValueError(
            "Formatted prompt is not a prefix of the full conversation."
        )

    # Extract the response, including template termination tokens.
    response_text = full_text[len(prompt_text):]

    # Tokenize the two parts independently.
    prompt_ids = tokenizer.encode(
        prompt_text,
        add_special_tokens=False,
    )

    response_ids = tokenizer.encode(
        response_text,
        add_special_tokens=False,
    )

    # Concatenate after tokenization.
    input_ids = prompt_ids + response_ids

    prompt_length = len(prompt_ids)

    # Locate the end-of-response token.
    eos_token_id = tokenizer.eos_token_id

    if eos_token_id not in response_ids:
        raise ValueError("Response does not contain an EOS token.")

    eos_position = (
        prompt_length + response_ids.index(eos_token_id)
    )

    # Supervise only response tokens through EOS.
    labels = [
        token_id
        if prompt_length <= i <= eos_position
        else IGNORE_INDEX
        for i, token_id in enumerate(input_ids)
    ]

    attention_mask = [1] * len(input_ids)

    target_length = sum(
        label != IGNORE_INDEX for label in labels
    )

    return {
        "problem_id": record["problem_id"],
        "submission_id": record["submission_id"],
        "language": record["language"],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "sequence_length": len(input_ids),
        "prompt_length": prompt_length,
        "target_length": target_length,
    }