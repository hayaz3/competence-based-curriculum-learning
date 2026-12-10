
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "dspy==3.0.0b2",
#     "datasets==4.0.*",
#     "bounded-subprocess==2.3.1",
#     "abstractions>=0.4.0",
# ]
# [tool.uv]
# exclude-newer = "2025-08-05T00:00:00Z"
# ///

import argparse
import runpy
import sys
from pathlib import Path

import datasets

BENCHMARK_SCRIPT = (
    Path.home()
    / "Ag-LivecodeBench-X"
    / "livecodebench_x_lowmem.py"
)

DATASET_DIR = Path(
    "/mnt/e/CurrLearning V3/Datasets/Ag-LiveCodeBench-X"
)

SUBSETS = {
    "tuning": (
        DATASET_DIR / "ag_livecodebench_tuning.parquet",
        199,
    ),
    "final": (
        DATASET_DIR / "ag_livecodebench_final.parquet",
        300,
    ),
}

parser = argparse.ArgumentParser(add_help=False)

parser.add_argument(
    "--subset",
    required=True,
    choices=SUBSETS.keys(),
)

args, benchmark_args = parser.parse_known_args()

dataset_path, expected_count = SUBSETS[args.subset]

if not BENCHMARK_SCRIPT.is_file():
    raise FileNotFoundError(BENCHMARK_SCRIPT)

if not dataset_path.is_file():
    raise FileNotFoundError(dataset_path)

original_load_dataset = datasets.load_dataset


def redirected_load_dataset(path, *args, **kwargs):

    if path != "nuprl/Ag-LiveCodeBench-X":
        return original_load_dataset(path, *args, **kwargs)

    if kwargs.get("split") != "test":
        raise ValueError("Unexpected benchmark split requested.")

    dataset = original_load_dataset(
        "parquet",
        data_files={"test": str(dataset_path)},
        split="test",
        keep_in_memory=False,
    )

    if len(dataset) != expected_count:
        raise ValueError(
            f"Expected {expected_count} problems, "
            f"found {len(dataset)}."
        )

    if len(set(dataset["question_id"])) != expected_count:
        raise ValueError("Duplicate question IDs detected.")

    print(f"Benchmark subset: {dataset_path.name}", flush=True)
    print(f"Problems loaded: {len(dataset)}", flush=True)

    return dataset


datasets.load_dataset = redirected_load_dataset

original_argv = sys.argv.copy()

try:
    sys.argv = [str(BENCHMARK_SCRIPT), *benchmark_args]

    runpy.run_path(
        str(BENCHMARK_SCRIPT),
        run_name="__main__",
    )

finally:
    datasets.load_dataset = original_load_dataset
    sys.argv = original_argv
