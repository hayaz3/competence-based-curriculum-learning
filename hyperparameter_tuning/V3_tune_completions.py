
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pyarrow",
# ]
# ///

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path("/workspace")

MODEL_PATH = ROOT / "models/Qwen2.5-Coder-3B-Instruct"

VLLM_EXECUTABLE = (
    ROOT / "environments/vllm-env/bin/vllm"
)

BENCHMARK_WRAPPER = (
    ROOT / "scripts/V3_benchmark_wrapper.py"
)

BENCHMARK_DIR = ROOT / "Ag-LiveCodeBench-X"

DATASET_PATH = (
    ROOT / "datasets/ag_livecodebench_tuning.parquet"
)

CHECKPOINT_DIR = ROOT / "tuning/checkpoints"
COMPLETION_DIR = ROOT / "tuning/completions"
LOG_DIR = ROOT / "tuning/logs"
STATUS_DIR = ROOT / "tuning/status"

HOST = "127.0.0.1"
PORT = 8000

API_BASE = f"http://{HOST}:{PORT}/v1"

SERVER_TIMEOUT = 900
GPU_MEMORY_UTILIZATION = 0.85

TEMPERATURE = 0
TOP_P = 0.95
MAX_TOKENS = 4096
NUM_CONCURRENT = 4
NUM_COMPLETIONS = 1

EXPECTED_PROBLEMS = 199

EPOCHS = [1, 2]

LANGUAGES = {
    "C": "c",
    "C++": "cpp",
    "Java": "java",
    "Python": "python",
}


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
# BENCHMARK DATASET VERIFICATION
# ============================================================

def load_expected_question_ids():

    table = pq.read_table(
        DATASET_PATH,
        columns=["question_id"],
    )

    ids = table.column("question_id").to_pylist()

    if len(ids) != EXPECTED_PROBLEMS:

        raise ValueError(
            f"Expected {EXPECTED_PROBLEMS} benchmark "
            f"problems, found {len(ids)}."
        )

    if len(set(ids)) != EXPECTED_PROBLEMS:

        raise ValueError(
            "Duplicate benchmark question IDs."
        )

    return set(ids)


# ============================================================
# COMPLETION FILE VERIFICATION
# ============================================================

def verify_completion_file(path, expected_ids):

    if not path.is_file():

        return False, "File does not exist"

    try:

        records = []

        with path.open(encoding="utf-8") as f:

            for line in f:

                records.append(json.loads(line))

        if len(records) != EXPECTED_PROBLEMS:

            return False, (
                f"Expected {EXPECTED_PROBLEMS} records, "
                f"found {len(records)}"
            )

        ids = [
            record["question_id"]
            for record in records
        ]

        if len(set(ids)) != EXPECTED_PROBLEMS:

            return False, "Duplicate question IDs"

        if set(ids) != expected_ids:

            return False, "Unexpected question IDs"

        if any(
            "solution" not in record
            for record in records
        ):

            return False, "Missing solution field"

        null_solutions = sum(
            record["solution"] is None
            for record in records
        )

        return True, (
            f"{len(records)} verified records; "
            f"{null_solutions} null solutions"
        )

    except Exception as error:

        return False, repr(error)


# ============================================================
# CHECKPOINT VERIFICATION
# ============================================================

def verify_checkpoints(config_name, rank):

    adapters = {}

    for epoch in EPOCHS:

        checkpoint = (
            CHECKPOINT_DIR
            / config_name
            / f"epoch_{epoch}"
        )

        config_path = checkpoint / "adapter_config.json"

        weights_path = (
            checkpoint / "adapter_model.safetensors"
        )

        if not config_path.is_file():

            raise FileNotFoundError(config_path)

        if not weights_path.is_file():

            raise FileNotFoundError(weights_path)

        adapter_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if adapter_config["r"] != rank:

            raise ValueError(
                f"Unexpected LoRA rank: {checkpoint}"
            )

        adapter_name = f"{config_name}_e{epoch}"

        adapters[epoch] = {
            "name": adapter_name,
            "path": checkpoint,
        }

    return adapters


# ============================================================
# VLLM SERVER MANAGEMENT
# ============================================================

def api_request(endpoint):

    with urllib.request.urlopen(
        f"{API_BASE}/{endpoint}",
        timeout=5,
    ) as response:

        return json.loads(
            response.read().decode("utf-8")
        )


def wait_for_server(process, adapters):

    deadline = time.monotonic() + SERVER_TIMEOUT

    expected_models = {
        adapter["name"]
        for adapter in adapters.values()
    }

    print("Waiting for vLLM server...", flush=True)

    while time.monotonic() < deadline:

        if process.poll() is not None:

            raise RuntimeError(
                "vLLM exited before becoming ready. "
                "Inspect the server log."
            )

        try:

            response = api_request("models")

            available_models = {
                item["id"]
                for item in response["data"]
            }

            if expected_models <= available_models:

                print(
                    "vLLM server ready. "
                    "All epoch adapters registered.",
                    flush=True,
                )

                return

        except Exception:

            pass

        time.sleep(5)

    raise TimeoutError(
        "vLLM server did not become ready."
    )


def start_server(args, config_name, adapters, log_file):

    # Prevent accidentally connecting to another server.
    try:

        api_request("models")

    except Exception:

        pass

    else:

        raise RuntimeError(
            f"An inference server is already running "
            f"on port {PORT}."
        )

    command = [
        str(VLLM_EXECUTABLE),
        "serve",
        str(MODEL_PATH),
        "--served-model-name",
        "Qwen2.5-Coder-3B-Instruct",
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--enable-lora",
        "--max-lora-rank",
        str(args.rank),
        "--max-loras",
        "1",
        "--max-cpu-loras",
        "2",
        "--lora-modules",
    ]

    for adapter in adapters.values():

        command.append(
            f"{adapter['name']}={adapter['path']}"
        )

    environment = os.environ.copy()

    # Do not inherit the training virtual environment.
    environment.pop("VIRTUAL_ENV", None)
    environment.pop("PYTHONPATH", None)

    environment["PATH"] = (
        str(VLLM_EXECUTABLE.parent)
        + ":"
        + environment.get("PATH", "")
    )

    environment["PYTHONUNBUFFERED"] = "1"

    print(
        f"Starting vLLM for {config_name}",
        flush=True,
    )

    return subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=environment,
        cwd=ROOT,
        start_new_session=True,
    )


def stop_process_group(process):

    if process is None:

        return

    try:

        os.killpg(process.pid, signal.SIGTERM)

    except ProcessLookupError:

        return

    deadline = time.monotonic() + 60

    while time.monotonic() < deadline:

        process.poll()

        try:

            os.killpg(process.pid, 0)

        except ProcessLookupError:

            break

        time.sleep(1)

    else:

        try:

            os.killpg(process.pid, signal.SIGKILL)

        except ProcessLookupError:

            pass

    process.wait()


# ============================================================
# GENERATE ONE COMPLETION FILE
# ============================================================

def generate_completions(
    config_name,
    epoch,
    language,
    language_tag,
    adapter_name,
    expected_ids,
):

    filename = (
        f"{config_name}"
        f"_e{epoch}"
        f"_{language_tag}"
        f"_completions.jsonl"
    )

    final_path = COMPLETION_DIR / filename

    # In-progress files remain outside the download directory.
    partial_dir = STATUS_DIR / "partial_completions"

    partial_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    partial_path = partial_dir / filename

    log_path = (
        LOG_DIR
        / filename.replace(
            "_completions.jsonl",
            "_generation.log",
        )
    )

    # Skip verified, previously completed files.
    if final_path.exists():

        valid, message = verify_completion_file(
            final_path, expected_ids
        )

        if valid:

            print(
                f"SKIP: {filename} | {message}",
                flush=True,
            )

            return "skipped"

        raise RuntimeError(
            f"Existing final file is invalid: "
            f"{final_path} | {message}"
        )

    # Restart incomplete generation from scratch.
    if partial_path.exists():

        partial_path.unlink()

    command = [
        "uv",
        "run",
        str(BENCHMARK_WRAPPER),
        "--subset",
        "tuning",
        "completions",
        "--model-name",
        f"openai/{adapter_name}",
        "--completions-path",
        str(partial_path),
        "--temperature",
        str(TEMPERATURE),
        "--num-concurrent",
        str(NUM_CONCURRENT),
        "--max-tokens",
        str(MAX_TOKENS),
        "--language",
        language,
        "--top-p",
        str(TOP_P),
        "--num-completions",
        str(NUM_COMPLETIONS),
    ]

    environment = os.environ.copy()

    environment.pop("VIRTUAL_ENV", None)
    environment.pop("PYTHONPATH", None)

    environment["OPENAI_API_BASE"] = API_BASE
    environment["OPENAI_API_KEY"] = "EMPTY"
    environment["PYTHONUNBUFFERED"] = "1"

    print(
        f"GENERATING: {filename}",
        flush=True,
    )

    generation_process = None

    with log_path.open(
        "a", encoding="utf-8"
    ) as log_file:

        try:

            generation_process = subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=environment,
                cwd=BENCHMARK_DIR,
                start_new_session=True,
            )

            return_code = generation_process.wait()

            if return_code != 0:

                raise RuntimeError(
                    f"Generation failed: {filename}. "
                    f"See {log_path}"
                )

        finally:

            stop_process_group(generation_process)

    valid, message = verify_completion_file(
        partial_path, expected_ids
    )

    if not valid:

        raise RuntimeError(
            f"Completion verification failed: "
            f"{filename} | {message}"
        )

    # Publish the file only after successful verification.
    os.replace(partial_path, final_path)

    print(
        f"COMPLETE: {filename} | {message}",
        flush=True,
    )

    return "generated"


# ============================================================
# GENERATE ALL EPOCH/LANGUAGE COMBINATIONS
# ============================================================

def run(args):

    config_name = configuration_name(args)

    for directory in [
        COMPLETION_DIR,
        LOG_DIR,
        STATUS_DIR,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    expected_ids = load_expected_question_ids()

    adapters = verify_checkpoints(
        config_name,
        args.rank,
    )

    print(
        f"\nCONFIGURATION: {config_name}",
        flush=True,
    )

    print(
        f"Expected completion files: "
        f"{len(EPOCHS) * len(LANGUAGES)}",
        flush=True,
    )

    # Check whether generation is already complete.
    pending = []

    for epoch in EPOCHS:

        for language, tag in LANGUAGES.items():

            path = COMPLETION_DIR / (
                f"{config_name}_e{epoch}"
                f"_{tag}_completions.jsonl"
            )

            if path.exists():

                valid, message = verify_completion_file(
                    path, expected_ids
                )

                if not valid:

                    raise RuntimeError(
                        f"Invalid existing file: "
                        f"{path} | {message}"
                    )

            else:

                pending.append((epoch, language, tag))

    generated = 0
    skipped = (
        len(EPOCHS) * len(LANGUAGES)
        - len(pending)
    )

    start_time = time.time()

    if pending:

        server_log_path = (
            LOG_DIR / f"{config_name}_vllm.log"
        )

        server_process = None

        with server_log_path.open(
            "a", encoding="utf-8"
        ) as server_log:

            try:

                server_process = start_server(
                    args,
                    config_name,
                    adapters,
                    server_log,
                )

                wait_for_server(
                    server_process,
                    adapters,
                )

                for epoch, language, tag in pending:

                    if server_process.poll() is not None:

                        raise RuntimeError(
                            "vLLM server exited unexpectedly."
                        )

                    result = generate_completions(
                        config_name=config_name,
                        epoch=epoch,
                        language=language,
                        language_tag=tag,
                        adapter_name=adapters[epoch]["name"],
                        expected_ids=expected_ids,
                    )

                    if result == "generated":

                        generated += 1

                    else:

                        skipped += 1

            finally:

                print(
                    "Stopping vLLM server...",
                    flush=True,
                )

                stop_process_group(server_process)

    else:

        print(
            "All completion files already verified.",
            flush=True,
        )

    # Final verification of all 12 files.
    for epoch in EPOCHS:

        for tag in LANGUAGES.values():

            path = COMPLETION_DIR / (
                f"{config_name}_e{epoch}"
                f"_{tag}_completions.jsonl"
            )

            valid, message = verify_completion_file(
                path, expected_ids
            )

            if not valid:

                raise RuntimeError(
                    f"Final verification failed: "
                    f"{path} | {message}"
                )

    summary = {
        "configuration": config_name,
        "status": "completions_complete",
        "expected_files": 8,
        "verified_files": 8,
        "newly_generated_files": generated,
        "previously_completed_files": skipped,
        "benchmark_problems_per_file": EXPECTED_PROBLEMS,
        "total_completion_records": (
            8 * EXPECTED_PROBLEMS
        ),
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "num_concurrent": NUM_CONCURRENT,
        "elapsed_seconds": time.time() - start_time,
    }

    status_path = (
        STATUS_DIR
        / f"{config_name}_completions_complete.json"
    )

    temporary_status = status_path.with_suffix(".tmp")

    temporary_status.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    os.replace(temporary_status, status_path)

    print("\nCOMPLETION GENERATION COMPLETE")
    print(json.dumps(summary, indent=4))


def handle_termination(signum, frame):

    raise SystemExit(128 + signum)


if __name__ == "__main__":

    signal.signal(
        signal.SIGTERM,
        handle_termination,
    )

    run(parse_args())
