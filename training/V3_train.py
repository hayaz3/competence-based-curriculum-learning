
import argparse
from collections import Counter
import csv
import json
import math
import random
import time
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from transformers import AutoModelForCausalLM, set_seed
from peft import LoraConfig, TaskType, get_peft_model
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from V3_sample_preparation import (
    load_tokenizer,
    prepare_sample,
    IGNORE_INDEX,
)

# ============================================================
# PATHS AND FIXED SETTINGS
# ============================================================

ROOT = Path("/workspace")

MODEL_PATH = ROOT / "models/Qwen2.5-Coder-3B-Instruct"

TRAIN_PATH = ROOT / "datasets/codenet/V3_codenet_train.jsonl"

VAL_PATH = ROOT / "datasets/codenet/V3_codenet_train_val.jsonl"

CHECKPOINT_DIR = ROOT / "training/checkpoints"
METRICS_DIR = ROOT / "training/metrics"

LANGUAGES = ["C", "C++", "Java", "Python"]

SEED = 42
EPOCHS = 1
MICRO_BATCH_SIZE = 1
MAX_SEQUENCE_LENGTH = 4096

LORA_ALPHA = 32
LORA_TARGET_MODULES = "all-linear"

WEIGHT_DECAY = 0.0
BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-8
MAX_GRAD_NORM = 1.0

DEVICE = torch.device("cuda:0")


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

CURRICULA = {
    "C1": ["Java", "C++", "Python", "C"],
    "C2": ["C", "Python", "C++", "Java"],
    "C3": ["C++", "Python", "C", "Java"],
    "C4": ["C", "C++", "Java", "Python"],
    "C5": ["Python", "Java", "C++", "C"],
    "C6": None,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curriculum", choices=CURRICULA, required=True)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def make_batches(samples, curriculum, batch_size=8):
    if curriculum == "C6":
        indices = list(range(len(samples)))
        random.Random(SEED).shuffle(indices)
        return [("Mixed", indices[i:i+batch_size])
                for i in range(0, len(indices), batch_size)]
    batches = []
    for language in CURRICULA[curriculum]:
        indices = [i for i, sample in enumerate(samples)
                   if sample["language"] == language]
        random.Random(SEED).shuffle(indices)
        batches.extend((language, indices[i:i+batch_size])
                       for i in range(0, len(indices), batch_size))
    return batches


# ============================================================
# DATA PREPARATION
# ============================================================

def load_dataset(path, tokenizer, expected_count):

    samples = []
    submission_ids = set()

    with path.open(encoding="utf-8") as f:

        for line in tqdm(
            f,
            total=expected_count,
            desc=f"Preparing {path.name}",
        ):

            record = json.loads(line)

            sample = prepare_sample(record, tokenizer)

            if sample["sequence_length"] > MAX_SEQUENCE_LENGTH:

                raise ValueError(
                    f"Sequence limit exceeded: "
                    f"{sample['submission_id']}"
                )

            if sample["submission_id"] in submission_ids:

                raise ValueError(
                    f"Duplicate submission: "
                    f"{sample['submission_id']}"
                )

            submission_ids.add(sample["submission_id"])

            samples.append(sample)

    if len(samples) != expected_count:

        raise ValueError(
            f"Expected {expected_count} samples, "
            f"found {len(samples)}."
        )

    return samples


def sample_to_device(sample):

    input_ids = torch.tensor(
        sample["input_ids"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        sample["attention_mask"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    labels = torch.tensor(
        sample["labels"],
        dtype=torch.long,
        device=DEVICE,
    ).unsqueeze(0)

    return input_ids, attention_mask, labels


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def initialize_model(args):

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.bfloat16,
        local_files_only=True,
    )

    model.to(DEVICE)

    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=LORA_ALPHA,
        lora_dropout=args.dropout,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        init_lora_weights=True,
        use_rslora=False,
    )

    model = get_peft_model(
        model,
        lora_config,
        autocast_adapter_dtype=True,
    )

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False,
        }
    )

    model.enable_input_require_grads()

    model.print_trainable_parameters()

    return model


# ============================================================
# RESPONSE-TOKEN LOSS
# ============================================================

def calculate_loss_sum(model, sample):

    input_ids, attention_mask, labels = (
        sample_to_device(sample)
    )

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )

    # Causal language modeling:
    # position t predicts the token at position t+1.
    shifted_logits = outputs.logits[:, :-1, :]
    shifted_labels = labels[:, 1:]

    # Select only response tokens contributing to loss.
    target_mask = shifted_labels != IGNORE_INDEX

    target_logits = shifted_logits[target_mask]
    target_labels = shifted_labels[target_mask]

    target_count = target_labels.numel()

    if target_count != sample["target_length"]:

        raise ValueError(
            "Unexpected supervised target-token count."
        )

    if target_count == 0:

        raise ValueError("Sample has no supervised tokens.")

    loss_sum = F.cross_entropy(
        target_logits.float(),
        target_labels,
        reduction="sum",
    )

    return loss_sum, target_count


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(model, samples):

    model.eval()

    loss_sums = {
        language: 0.0
        for language in LANGUAGES
    }

    token_counts = {
        language: 0
        for language in LANGUAGES
    }

    for sample in tqdm(samples, desc="Validation"):

        loss_sum, target_count = calculate_loss_sum(
            model, sample
        )

        language = sample["language"]

        loss_value = loss_sum.item()

        if not math.isfinite(loss_value):

            raise FloatingPointError(
                "Non-finite validation loss."
            )

        loss_sums[language] += loss_value
        token_counts[language] += target_count

    results = {
        "overall": (
            sum(loss_sums.values())
            / sum(token_counts.values())
        )
    }

    for language in LANGUAGES:

        results[language] = (
            loss_sums[language]
            / token_counts[language]
        )

    model.train()

    return results


# ============================================================
# METRICS LOGGING
# ============================================================

def write_validation(writer, file_handle, checkpoint, optimizer_step,
                     samples_seen, results):
    writer.writerow({
        "checkpoint": checkpoint, "optimizer_step": optimizer_step,
        "samples_seen": samples_seen, "overall_loss": results["overall"],
        "c_loss": results["C"], "cpp_loss": results["C++"],
        "java_loss": results["Java"], "python_loss": results["Python"],
    })
    file_handle.flush()
    print(f"\nValidation at checkpoint {checkpoint}")
    for language, loss in results.items():
        print(f"  {language}: {loss:.6f}")


def train(args):

    args.rank = 128
    args.dropout = 0.0
    args.batch_size = 8
    args.learning_rate = 2e-5
    set_seed(SEED)
    config_name = args.curriculum
    tokenizer = load_tokenizer()
    train_samples = load_dataset(TRAIN_PATH, tokenizer, 13740)
    val_samples = load_dataset(VAL_PATH, tokenizer, 412)
    for samples, count in [(train_samples, 3435), (val_samples, 103)]:
        if Counter(x["language"] for x in samples) != {l: count for l in LANGUAGES}:
            raise ValueError("Unexpected language distribution")
    if {x["problem_id"] for x in train_samples} & {x["problem_id"] for x in val_samples}:
        raise ValueError("Training/validation overlap")
    batches = make_batches(train_samples, args.curriculum)
    flat = [i for _, batch in batches for i in batch]
    if sorted(flat) != list(range(13740)):
        raise ValueError("Training exposure mismatch")
    expected_updates = 1718 if args.curriculum == "C6" else 1720
    if len(batches) != expected_updates:
        raise ValueError("Unexpected batch count")
    milestones = [3435, 6870, 10305, 13740]
    print(f"{config_name}: {len(batches)} updates, {len(flat)} samples")
    if args.check_only:
        seen = 0
        checkpoint = 0
        for step, (language, batch) in enumerate(batches, 1):
            seen += len(batch)
            if seen >= milestones[checkpoint]:
                checkpoint += 1
                print(f"Checkpoint {checkpoint}: step={step}, samples={seen}, language={language}")
        print("CHECKS PASSED (no training performed)")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 unavailable")
    run_checkpoint_dir = CHECKPOINT_DIR / config_name
    run_metrics_dir = METRICS_DIR / config_name
    if run_checkpoint_dir.exists() or run_metrics_dir.exists():
        raise FileExistsError(f"Configuration already exists: {config_name}")
    run_checkpoint_dir.mkdir(parents=True)
    run_metrics_dir.mkdir(parents=True)

    configuration = {
        "configuration": config_name,
        "curriculum": args.curriculum,
        "language_order": CURRICULA[args.curriculum],
        "milestones": milestones,
        "expected_updates": expected_updates,
        "model": str(MODEL_PATH),
        "seed": SEED,
        "epochs": EPOCHS,
        "training_samples": 13740,
        "validation_samples": 412,
        "learning_rate": args.learning_rate,
        "effective_batch_size": args.batch_size,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "lora_rank": args.rank,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": args.dropout,
        "lora_target_modules": LORA_TARGET_MODULES,
        "lora_scaling": LORA_ALPHA / args.rank,
        "rslora": False,
        "quantization": None,
        "base_model_dtype": "bfloat16",
        "adapter_autocast_dtype": True,
        "optimizer": "AdamW",
        "weight_decay": WEIGHT_DECAY,
        "beta1": BETA1,
        "beta2": BETA2,
        "epsilon": EPSILON,
        "warmup_steps": 0,
        "learning_rate_schedule": "constant",
        "max_gradient_norm": MAX_GRAD_NORM,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "loss": "response-token cross entropy",
        "gradient_normalization": "target tokens",
    }

    (run_metrics_dir / "configuration.json").write_text(
        json.dumps(configuration, indent=4),
        encoding="utf-8",
    )

    print("\nCONFIGURATION")
    print(json.dumps(configuration, indent=4))

    model = initialize_model(args)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        betas=(BETA1, BETA2),
        eps=EPSILON,
        weight_decay=WEIGHT_DECAY,
    )

    optimizer_step = 0
    samples_seen = 0
    checkpoint = 0
    interval_loss_sum = 0.0
    interval_tokens = 0
    interval_samples = 0
    interval_languages = Counter()
    start_time = time.time()
    training_fields = ["checkpoint_interval", "stage_language", "optimizer_step",
                       "samples_seen", "samples_in_batch", "target_tokens",
                       "training_loss", "gradient_norm_before_clipping",
                       "learning_rate", "elapsed_seconds"]
    validation_fields = ["checkpoint", "optimizer_step", "samples_seen",
                         "overall_loss", "c_loss", "cpp_loss", "java_loss", "python_loss"]
    with (run_metrics_dir / "training_loss.csv").open("w", newline="", encoding="utf-8") as training_file, (run_metrics_dir / "validation_loss.csv").open("w", newline="", encoding="utf-8") as validation_file:
        training_writer = csv.DictWriter(training_file, fieldnames=training_fields)
        validation_writer = csv.DictWriter(validation_file, fieldnames=validation_fields)
        training_writer.writeheader()
        validation_writer.writeheader()
        write_validation(validation_writer, validation_file, 0, 0, 0, validate(model, val_samples))
        progress = tqdm(batches, desc=f"Training {config_name}")
        for language, batch_indices in progress:
            batch_target_tokens = sum(train_samples[i]["target_length"] for i in batch_indices)
            optimizer.zero_grad(set_to_none=True)
            batch_loss_sum = 0.0
            for index in batch_indices:
                sample = train_samples[index]
                loss_sum, target_count = calculate_loss_sum(model, sample)
                loss_value = loss_sum.detach().item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"Non-finite training loss: {sample['submission_id']}")
                normalized_loss = loss_sum / batch_target_tokens
                normalized_loss.backward()
                batch_loss_sum += loss_value
                del loss_sum, normalized_loss
            gradient_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, MAX_GRAD_NORM, error_if_nonfinite=True)
            optimizer.step()
            optimizer_step += 1
            samples_seen += len(batch_indices)
            interval_samples += len(batch_indices)
            interval_languages.update(train_samples[i]["language"] for i in batch_indices)
            interval_loss_sum += batch_loss_sum
            interval_tokens += batch_target_tokens
            batch_loss = batch_loss_sum / batch_target_tokens
            training_writer.writerow({
                "checkpoint_interval": checkpoint + 1, "stage_language": language,
                "optimizer_step": optimizer_step, "samples_seen": samples_seen,
                "samples_in_batch": len(batch_indices), "target_tokens": batch_target_tokens,
                "training_loss": batch_loss, "gradient_norm_before_clipping": gradient_norm.item(),
                "learning_rate": optimizer.param_groups[0]["lr"], "elapsed_seconds": time.time()-start_time,
            })
            training_file.flush()
            progress.set_postfix(loss=f"{batch_loss:.4f}", grad=f"{gradient_norm.item():.3f}", language=language, samples=samples_seen)
            if samples_seen >= milestones[checkpoint]:
                checkpoint += 1
                optimizer.zero_grad(set_to_none=True)
                results = validate(model, val_samples)
                write_validation(validation_writer, validation_file, checkpoint, optimizer_step, samples_seen, results)
                checkpoint_path = run_checkpoint_dir / f"checkpoint_{checkpoint}"
                model.save_pretrained(str(checkpoint_path), safe_serialization=True)
                tokenizer.save_pretrained(str(checkpoint_path))
                summary = {"checkpoint": checkpoint, "stage_language": language,
                           "optimizer_step": optimizer_step, "samples_seen": samples_seen,
                           "interval_samples": interval_samples, "interval_language_counts": dict(interval_languages),
                           "training_loss": interval_loss_sum / interval_tokens,
                           "training_target_tokens": interval_tokens, "validation_loss": results,
                           "elapsed_seconds": time.time()-start_time, "checkpoint_path": str(checkpoint_path)}
                (run_metrics_dir / f"checkpoint_{checkpoint}_summary.json").write_text(json.dumps(summary, indent=4), encoding="utf-8")
                print(f"Checkpoint saved: {checkpoint_path}")
                interval_loss_sum = 0.0
                interval_tokens = 0
                interval_samples = 0
                interval_languages.clear()
    if optimizer_step != expected_updates or samples_seen != 13740 or checkpoint != 4:
        raise RuntimeError("Training exposure or checkpoint mismatch")
    final_summary = {"configuration": config_name, "status": "training_complete",
                     "epochs_completed": 1, "optimizer_updates": optimizer_step,
                     "sample_presentations": samples_seen, "checkpoints": checkpoint,
                     "elapsed_seconds": time.time()-start_time}
    (run_metrics_dir / "training_complete.json").write_text(json.dumps(final_summary, indent=4), encoding="utf-8")
    print("\nTRAINING COMPLETE")
    print(json.dumps(final_summary, indent=4))


if __name__ == "__main__":
    train(parse_args())
