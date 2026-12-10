
import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path("/workspace")

SCRIPT_DIR = ROOT / "scripts/tuning"

TRAIN_SCRIPT = SCRIPT_DIR / "V3_tune_train.py"

COMPLETION_SCRIPT = SCRIPT_DIR / "V3_tune_completions.py"

TRAIN_PYTHON = (
    ROOT / "environments/train-env/bin/python"
)

CHECKPOINT_DIR = ROOT / "tuning/checkpoints"
COMPLETION_DIR = ROOT / "tuning/completions"
METRICS_DIR = ROOT / "tuning/metrics"
LOG_DIR = ROOT / "tuning/logs"
STATUS_DIR = ROOT / "tuning/status"

ROUND_STATUS_PATH = STATUS_DIR / "round_1_status.json"

LEARNING_RATES = [2e-5, 1e-4]

RANKS = [32, 128]

BATCH_SIZE = 8
DROPOUT = 0.0

EPOCHS = [1, 2]

LANGUAGES = ["c", "cpp", "java", "python"]

TRAIN_SAMPLES = 13740
BENCHMARK_PROBLEMS = 199
FILES_PER_CONFIG = len(EPOCHS) * len(LANGUAGES)
RECORDS_PER_CONFIG = FILES_PER_CONFIG * BENCHMARK_PROBLEMS


# ============================================================
# CONFIGURATION GRID
# ============================================================

def build_configurations():

    configurations = []

    index = 1

    for learning_rate in LEARNING_RATES:

        for rank in RANKS:

            config_id = f"R1_{index:02d}"

            lr_tag = f"{learning_rate:.0e}"
            lr_tag = lr_tag.replace("e-0", "e-")
            lr_tag = lr_tag.replace("e+0", "e+")

            name = (
                f"{config_id}"
                f"_lr{lr_tag}"
                f"_r{rank}"
                f"_b{BATCH_SIZE}"
                f"_d{DROPOUT:g}"
            )

            configurations.append({
                "config_id": config_id,
                "name": name,
                "learning_rate": learning_rate,
                "rank": rank,
                "batch_size": BATCH_SIZE,
                "dropout": DROPOUT,
            })

            index += 1

    return configurations


# ============================================================
# GENERAL UTILITIES
# ============================================================

def timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def log(message):

    print(
        f"[{timestamp()}] {message}",
        flush=True,
    )


def write_json_atomic(path, data):

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )

    os.replace(temporary_path, path)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--list-configurations",
        action="store_true",
        help="Display the Round 1 grid without running.",
    )

    return parser.parse_args()


def configuration_arguments(config):

    return [
        "--config-id",
        config["config_id"],
        "--learning-rate",
        str(config["learning_rate"]),
        "--rank",
        str(config["rank"]),
        "--batch-size",
        str(config["batch_size"]),
        "--dropout",
        str(config["dropout"]),
    ]


# ============================================================
# TRAINING CHECKPOINT VERIFICATION
# ============================================================

def training_complete(config):

    name = config["name"]

    marker = (
        METRICS_DIR
        / name
        / "training_complete.json"
    )

    if not marker.is_file():

        return False

    summary = json.loads(
        marker.read_text(encoding="utf-8")
    )

    expected_updates = (
        (TRAIN_SAMPLES + config["batch_size"] - 1)
        // config["batch_size"]
    ) * len(EPOCHS)

    if (
        summary.get("configuration") != name
        or summary.get("status") != "training_complete"
        or summary.get("epochs_completed") != len(EPOCHS)
        or summary.get("optimizer_updates") != expected_updates
        or summary.get("sample_presentations") != TRAIN_SAMPLES * len(EPOCHS)
    ):

        raise RuntimeError(
            f"Invalid training completion marker: {marker}"
        )

    for epoch in EPOCHS:

        checkpoint = (
            CHECKPOINT_DIR
            / name
            / f"epoch_{epoch}"
        )

        for filename in [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]:

            path = checkpoint / filename

            if not path.is_file() or path.stat().st_size == 0:

                raise RuntimeError(
                    f"Missing or empty checkpoint file: {path}"
                )

        adapter_config = json.loads(
            (checkpoint / "adapter_config.json")
            .read_text(encoding="utf-8")
        )

        if adapter_config.get("r") != config["rank"]:

            raise RuntimeError(
                f"Incorrect checkpoint rank: {checkpoint}"
            )

    return True


# ============================================================
# COMPLETION STATUS
# ============================================================

def count_completion_files(config):

    name = config["name"]

    count = 0

    for epoch in EPOCHS:

        for language in LANGUAGES:

            path = COMPLETION_DIR / (
                f"{name}_e{epoch}"
                f"_{language}_completions.jsonl"
            )

            if path.is_file():

                count += 1

    return count


def completion_marker_valid(config):

    name = config["name"]

    marker = STATUS_DIR / (
        f"{name}_completions_complete.json"
    )

    if not marker.is_file():

        return False

    summary = json.loads(
        marker.read_text(encoding="utf-8")
    )

    if (
        summary.get("configuration") != name
        or summary.get("status") != "completions_complete"
        or summary.get("verified_files") != FILES_PER_CONFIG
        or summary.get("total_completion_records") != RECORDS_PER_CONFIG
    ):

        raise RuntimeError(
            f"Invalid completion marker: {marker}"
        )

    return count_completion_files(config) == FILES_PER_CONFIG


# ============================================================
# SUBPROCESS MANAGEMENT
# ============================================================

def stop_process(process):

    if process is None:

        return

    if process.poll() is not None:

        return

    # Allow the child to perform its own cleanup.
    process.terminate()

    try:

        process.wait(timeout=180)

    except subprocess.TimeoutExpired:

        try:

            os.killpg(
                process.pid,
                signal.SIGKILL,
            )

        except ProcessLookupError:

            pass

        process.wait()


def run_subprocess(command, log_path):

    environment = os.environ.copy()

    environment.pop("VIRTUAL_ENV", None)
    environment.pop("PYTHONPATH", None)

    environment["PYTHONUNBUFFERED"] = "1"

    log(f"Command: {' '.join(command)}")
    log(f"Log file: {log_path}")

    process = None

    with log_path.open(
        "a", encoding="utf-8"
    ) as log_file:

        log_file.write(
            f"\n{'=' * 60}\n"
            f"Started: {timestamp()}\n"
            f"{'=' * 60}\n"
        )

        log_file.flush()

        try:

            process = subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                env=environment,
                start_new_session=True,
            )

            return_code = process.wait()

            if return_code != 0:

                raise RuntimeError(
                    f"Subprocess exited with code "
                    f"{return_code}. See {log_path}"
                )

        finally:

            stop_process(process)


# ============================================================
# GPU AVAILABILITY
# ============================================================

def wait_for_gpu(timeout=180):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        active_processes = [
            line.strip()
            for line in result.stdout.splitlines()
            if line.strip()
        ]

        if not active_processes:

            log("GPU available.")
            return

        log(
            "Waiting for GPU processes to exit: "
            + ", ".join(active_processes)
        )

        time.sleep(5)

    raise RuntimeError(
        "GPU is still occupied. "
        "Inspect nvidia-smi before restarting."
    )


# ============================================================
# ROUND STATUS MANAGEMENT
# ============================================================

def initialize_status(configurations):

    if ROUND_STATUS_PATH.exists():

        status = json.loads(
            ROUND_STATUS_PATH.read_text(
                encoding="utf-8"
            )
        )

        previous_names = [
            item["name"]
            for item in status["configurations"]
        ]

        expected_names = [
            item["name"]
            for item in configurations
        ]

        if previous_names != expected_names:

            raise RuntimeError(
                "Existing Round 1 status does not "
                "match the current configuration grid."
            )

        return status

    return {
        "round": 1,
        "curriculum": "C6",
        "created_at": timestamp(),
        "updated_at": timestamp(),
        "status": "pending",
        "total_configurations": len(configurations),
        "expected_checkpoints": len(configurations) * len(EPOCHS),
        "expected_completion_files": len(configurations) * FILES_PER_CONFIG,
        "expected_completion_records": len(configurations) * RECORDS_PER_CONFIG,
        "configurations": [
            {
                **config,
                "status": "pending",
                "completion_files": 0,
            }
            for config in configurations
        ],
    }


def save_status(status):

    status["updated_at"] = timestamp()

    status["completed_configurations"] = sum(
        item["status"] == "complete"
        for item in status["configurations"]
    )

    for item in status["configurations"]:

        item["completion_files"] = (
            count_completion_files(item)
        )

    status["available_completion_files"] = sum(
        item["completion_files"]
        for item in status["configurations"]
    )

    write_json_atomic(
        ROUND_STATUS_PATH,
        status,
    )


# ============================================================
# TRAIN ONE CONFIGURATION
# ============================================================

def run_training(config):

    name = config["name"]

    if training_complete(config):

        log(f"Training already complete: {name}")
        return

    # Never silently overwrite interrupted training.
    if (
        (CHECKPOINT_DIR / name).exists()
        or (METRICS_DIR / name).exists()
    ):

        raise RuntimeError(
            f"Incomplete training artifacts exist for {name}. "
            "Preserve or archive them before restarting."
        )

    wait_for_gpu()

    command = [
        str(TRAIN_PYTHON),
        "-u",
        str(TRAIN_SCRIPT),
        *configuration_arguments(config),
    ]

    run_subprocess(
        command,
        LOG_DIR / f"{name}_training.log",
    )

    if not training_complete(config):

        raise RuntimeError(
            f"Training finished without valid "
            f"completion artifacts: {name}"
        )

    wait_for_gpu()

    log(f"Training verified: {name}")


# ============================================================
# GENERATE ALL COMPLETIONS FOR ONE CONFIGURATION
# ============================================================

def run_completions(config):

    name = config["name"]

    wait_for_gpu()

    command = [
        "uv",
        "run",
        str(COMPLETION_SCRIPT),
        *configuration_arguments(config),
    ]

    # Always invoke the completion script.
    # It verifies existing files and skips them when valid.
    run_subprocess(
        command,
        LOG_DIR / f"{name}_completions.log",
    )

    if not completion_marker_valid(config):

        raise RuntimeError(
            f"Completion generation is incomplete: {name}"
        )

    wait_for_gpu()

    log(f"All {FILES_PER_CONFIG} completion files verified: {name}")


# ============================================================
# ROUND 1 CONTROLLER
# ============================================================

def run_round(configurations):

    for directory in [
        CHECKPOINT_DIR,
        COMPLETION_DIR,
        METRICS_DIR,
        LOG_DIR,
        STATUS_DIR,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # Prevent multiple controllers running simultaneously.
    lock_path = STATUS_DIR / "round_1.lock"

    with lock_path.open("a") as lock_file:

        try:

            fcntl.flock(
                lock_file,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError:

            raise RuntimeError(
                "Another Round 1 controller is running."
            )

        status = initialize_status(configurations)

        status["status"] = "running"
        status["last_started_at"] = timestamp()
        status.pop("error", None)

        save_status(status)

        current_item = None

        try:

            for index, config in enumerate(
                configurations
            ):

                current_item = (
                    status["configurations"][index]
                )

                name = config["name"]

                log("=" * 60)

                log(
                    f"Configuration {index + 1}/"
                    f"{len(configurations)}: {name}"
                )

                current_item.pop("error", None)

                # --------------------------------------------
                # TRAINING
                # --------------------------------------------

                current_item["status"] = "training"

                save_status(status)

                run_training(config)

                current_item["training_completed_at"] = (
                    timestamp()
                )

                # --------------------------------------------
                # COMPLETION GENERATION
                # --------------------------------------------

                current_item["status"] = (
                    "generating_completions"
                )

                save_status(status)

                run_completions(config)

                # --------------------------------------------
                # CONFIGURATION COMPLETE
                # --------------------------------------------

                current_item["status"] = "complete"

                current_item["completed_at"] = (
                    timestamp()
                )

                save_status(status)

                log(f"CONFIGURATION COMPLETE: {name}")

                log(
                    f"Round progress: "
                    f"{status['completed_configurations']}"
                    f"/{len(configurations)} configurations"
                )

                log(
                    f"Available completion files: "
                    f"{status['available_completion_files']}"
                    f"/{len(configurations) * FILES_PER_CONFIG}"
                )

            # ================================================
            # FINAL ROUND VERIFICATION
            # ================================================

            for config in configurations:

                if not training_complete(config):

                    raise RuntimeError(
                        f"Final training verification failed: "
                        f"{config['name']}"
                    )

                if not completion_marker_valid(config):

                    raise RuntimeError(
                        f"Final completion verification failed: "
                        f"{config['name']}"
                    )

            status["status"] = "complete"

            status["completed_at"] = timestamp()

            save_status(status)

            if status["available_completion_files"] != len(configurations) * FILES_PER_CONFIG:

                raise RuntimeError(
                    "Unexpected final completion file count."
                )

            log("=" * 60)
            log("ROUND 1 COMPLETE")
            log(f"Configurations completed: {len(configurations)}/{len(configurations)}")
            log(f"Checkpoints completed: {len(configurations) * len(EPOCHS)}/{len(configurations) * len(EPOCHS)}")
            log(f"Completion files available: {len(configurations) * FILES_PER_CONFIG}/{len(configurations) * FILES_PER_CONFIG}")
            log(f"Total completion records: {len(configurations) * RECORDS_PER_CONFIG}")

        except BaseException as error:

            interrupted = isinstance(
                error,
                (KeyboardInterrupt, SystemExit),
            )

            failure_status = (
                "interrupted" if interrupted else "failed"
            )

            status["status"] = failure_status

            status["error"] = repr(error)

            if current_item is not None:

                current_item["status"] = failure_status

                current_item["error"] = repr(error)

            save_status(status)

            log(f"ROUND STOPPED: {repr(error)}")

            raise


# ============================================================
# ENTRY POINT
# ============================================================

def handle_termination(signum, frame):

    raise SystemExit(128 + signum)


def main():

    args = parse_args()

    configurations = build_configurations()

    if args.list_configurations:

        print("\nROUND 1 CONFIGURATIONS\n")

        for config in configurations:

            print(config["name"])

        print(f"\nTotal configurations: {len(configurations)}")
        print(f"Total checkpoints: {len(configurations) * len(EPOCHS)}")
        print(f"Total completion files: {len(configurations) * FILES_PER_CONFIG}")
        print(f"Total completion records: {len(configurations) * RECORDS_PER_CONFIG}")

        return

    run_round(configurations)


if __name__ == "__main__":

    signal.signal(
        signal.SIGTERM,
        handle_termination,
    )

    main()
