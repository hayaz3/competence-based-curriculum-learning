
import argparse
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

VAL_PATH = ROOT / "datasets/codenet/V3_codenet_tune_val.jsonl"

CHECKPOINT_DIR = ROOT / "tuning/checkpoints"
METRICS_DIR = ROOT / "tuning/metrics"

LANGUAGES = ["C", "C++", "Java", "Python"]

SEED = 42
EPOCHS = 2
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

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config-id", required=True
    )

    parser.add_argument(
        "--learning-rate", type=float, required=True
    )

    parser.add_argument(
        "--rank", type=int, required=True
    )

    parser.add_argument(
        "--batch-size", type=int, default=8
    )

    parser.add_argument(
        "--dropout", type=float, default=0.0
    )

    return parser.parse_args()


def configuration_name(args):

    lr = f"{args.learning_rate:.0e}"
    lr = lr.replace("e-0", "e-").replace("e+0", "e+")

    dropout = f"{args.dropout:g}"

    return (
        f"{args.config_id}"
        f"_lr{lr}"
        f"_r{args.rank}"
        f"_b{args.batch_size}"
        f"_d{dropout}"
    )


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

def write_validation(
    writer,
    file_handle,
    epoch,
    optimizer_step,
    results,
):

    writer.writerow({
        "epoch": epoch,
        "optimizer_step": optimizer_step,
        "overall_loss": results["overall"],
        "c_loss": results["C"],
        "cpp_loss": results["C++"],
        "java_loss": results["Java"],
        "python_loss": results["Python"],
    })

    file_handle.flush()

    print(f"\nValidation after epoch {epoch}")

    for language, loss in results.items():

        print(f"  {language}: {loss:.6f}")


# ============================================================
# TRAINING
# ============================================================

def train(args):

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is unavailable.")

    if not torch.cuda.is_bf16_supported():

        raise RuntimeError("BF16 is unavailable.")

    if args.batch_size <= 0:

        raise ValueError("Invalid effective batch size.")

    set_seed(SEED)

    config_name = configuration_name(args)

    run_checkpoint_dir = CHECKPOINT_DIR / config_name
    run_metrics_dir = METRICS_DIR / config_name

    # Do not silently overwrite an existing run.
    if run_checkpoint_dir.exists() or run_metrics_dir.exists():

        raise FileExistsError(
            f"Configuration already exists: {config_name}"
        )

    run_checkpoint_dir.mkdir(parents=True)
    run_metrics_dir.mkdir(parents=True)

    configuration = {
        "configuration": config_name,
        "curriculum": "C6",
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

    tokenizer = load_tokenizer()

    train_samples = load_dataset(
        TRAIN_PATH,
        tokenizer,
        expected_count=13740,
    )

    val_samples = load_dataset(
        VAL_PATH,
        tokenizer,
        expected_count=412,
    )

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

    updates_per_epoch = math.ceil(
        len(train_samples) / args.batch_size
    )

    expected_updates = updates_per_epoch * EPOCHS

    print(f"\nOptimizer updates per epoch: {updates_per_epoch}")
    print(f"Expected total updates: {expected_updates}")

    optimizer_step = 0
    start_time = time.time()

    training_fields = [
        "epoch",
        "optimizer_step",
        "epoch_optimizer_step",
        "samples_in_batch",
        "target_tokens",
        "training_loss",
        "gradient_norm_before_clipping",
        "learning_rate",
        "elapsed_seconds",
    ]

    validation_fields = [
        "epoch",
        "optimizer_step",
        "overall_loss",
        "c_loss",
        "cpp_loss",
        "java_loss",
        "python_loss",
    ]

    training_path = run_metrics_dir / "training_loss.csv"
    validation_path = run_metrics_dir / "validation_loss.csv"

    with (
        training_path.open(
            "w", newline="", encoding="utf-8"
        ) as training_file,

        validation_path.open(
            "w", newline="", encoding="utf-8"
        ) as validation_file
    ):

        training_writer = csv.DictWriter(
            training_file,
            fieldnames=training_fields,
        )

        validation_writer = csv.DictWriter(
            validation_file,
            fieldnames=validation_fields,
        )

        training_writer.writeheader()
        validation_writer.writeheader()

        # Validation before any optimizer updates.
        baseline_validation = validate(
            model, val_samples
        )

        write_validation(
            validation_writer,
            validation_file,
            epoch=0,
            optimizer_step=0,
            results=baseline_validation,
        )

        # ====================================================
        # EPOCH LOOP
        # ====================================================

        for epoch in range(1, EPOCHS + 1):

            print(f"\nStarting epoch {epoch}/{EPOCHS}")

            model.train()

            # Identical epoch-specific data order across
            # all hyperparameter configurations.
            indices = list(range(len(train_samples)))

            random.Random(
                SEED + epoch - 1
            ).shuffle(indices)

            epoch_loss_sum = 0.0
            epoch_target_tokens = 0
            epoch_optimizer_step = 0

            progress = tqdm(
                range(0, len(indices), args.batch_size),
                total=updates_per_epoch,
                desc=f"Epoch {epoch}",
            )

            for batch_start in progress:

                batch_indices = indices[
                    batch_start:
                    batch_start + args.batch_size
                ]

                batch_target_tokens = sum(
                    train_samples[index]["target_length"]
                    for index in batch_indices
                )

                optimizer.zero_grad(set_to_none=True)

                batch_loss_sum = 0.0

                # Micro-batch size = 1.
                # Accumulate gradients over effective batch.
                for index in batch_indices:

                    sample = train_samples[index]

                    loss_sum, target_count = (
                        calculate_loss_sum(model, sample)
                    )

                    loss_value = loss_sum.detach().item()

                    if not math.isfinite(loss_value):

                        raise FloatingPointError(
                            f"Non-finite training loss: "
                            f"{sample['submission_id']}"
                        )

                    # Normalize by total supervised tokens
                    # across the entire effective batch.
                    normalized_loss = (
                        loss_sum / batch_target_tokens
                    )

                    normalized_loss.backward()

                    batch_loss_sum += loss_value

                    del loss_sum, normalized_loss

                # Clip only after gradient accumulation.
                gradient_norm = (
                    torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        MAX_GRAD_NORM,
                        error_if_nonfinite=True,
                    )
                )

                optimizer.step()

                optimizer_step += 1
                epoch_optimizer_step += 1

                batch_loss = (
                    batch_loss_sum / batch_target_tokens
                )

                epoch_loss_sum += batch_loss_sum
                epoch_target_tokens += batch_target_tokens

                training_writer.writerow({
                    "epoch": epoch,
                    "optimizer_step": optimizer_step,
                    "epoch_optimizer_step":
                        epoch_optimizer_step,
                    "samples_in_batch": len(batch_indices),
                    "target_tokens": batch_target_tokens,
                    "training_loss": batch_loss,
                    "gradient_norm_before_clipping":
                        gradient_norm.item(),
                    "learning_rate":
                        optimizer.param_groups[0]["lr"],
                    "elapsed_seconds":
                        time.time() - start_time,
                })

                training_file.flush()

                progress.set_postfix(
                    loss=f"{batch_loss:.4f}",
                    grad=f"{gradient_norm.item():.3f}",
                    step=optimizer_step,
                )

            optimizer.zero_grad(set_to_none=True)

            epoch_loss = (
                epoch_loss_sum / epoch_target_tokens
            )

            print(
                f"\nEpoch {epoch} training loss: "
                f"{epoch_loss:.6f}"
            )

            # ================================================
            # END-OF-EPOCH VALIDATION
            # ================================================

            validation_results = validate(
                model, val_samples
            )

            write_validation(
                validation_writer,
                validation_file,
                epoch=epoch,
                optimizer_step=optimizer_step,
                results=validation_results,
            )

            # ================================================
            # SAVE LORA CHECKPOINT
            # ================================================

            checkpoint_path = (
                run_checkpoint_dir / f"epoch_{epoch}"
            )

            model.save_pretrained(
                str(checkpoint_path),
                safe_serialization=True,
            )

            tokenizer.save_pretrained(
                str(checkpoint_path)
            )

            epoch_summary = {
                "epoch": epoch,
                "optimizer_step": optimizer_step,
                "training_loss": epoch_loss,
                "training_target_tokens":
                    epoch_target_tokens,
                "validation_loss": validation_results,
                "elapsed_seconds":
                    time.time() - start_time,
                "checkpoint": str(checkpoint_path),
            }

            (
                run_metrics_dir
                / f"epoch_{epoch}_summary.json"
            ).write_text(
                json.dumps(epoch_summary, indent=4),
                encoding="utf-8",
            )

            print(f"Checkpoint saved: {checkpoint_path}")

    if optimizer_step != expected_updates:

        raise RuntimeError(
            f"Expected {expected_updates} updates, "
            f"performed {optimizer_step}."
        )

    final_summary = {
        "configuration": config_name,
        "status": "training_complete",
        "epochs_completed": EPOCHS,
        "optimizer_updates": optimizer_step,
        "sample_presentations":
            len(train_samples) * EPOCHS,
        "elapsed_seconds": time.time() - start_time,
    }

    (run_metrics_dir / "training_complete.json").write_text(
        json.dumps(final_summary, indent=4),
        encoding="utf-8",
    )

    print("\nTRAINING COMPLETE")
    print(json.dumps(final_summary, indent=4))


if __name__ == "__main__":

    train(parse_args())
