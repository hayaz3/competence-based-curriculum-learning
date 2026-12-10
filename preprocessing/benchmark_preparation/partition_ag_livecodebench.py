
from pathlib import Path
import random
import hashlib
import gc
import pyarrow as pa
import pyarrow.parquet as pq

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"E:\CurrLearning V3\Datasets\Ag-LiveCodeBench-X"
)

SEED = 42
TUNING_SIZE = 199
EXPECTED_TOTAL = 499
BATCH_SIZE = 1

ORIGINAL_FILES = sorted(
    BASE_DIR.glob("test-*-of-00005.parquet")
)

TUNING_FILE = BASE_DIR / "ag_livecodebench_tuning.parquet"
FINAL_FILE = BASE_DIR / "ag_livecodebench_final.parquet"
REPORT_FILE = BASE_DIR / "partition_report.txt"

report = []

def log(message=""):
    print(message, flush=True)
    report.append(str(message))

def record_hash(record):
    """Calculate a content fingerprint for one complete record."""
    digest = hashlib.sha256()

    for column in (
        "question_id",
        "question_content",
        "private_test_cases"
    ):
        value = record[column]

        if value is None:
            digest.update(b"\x00")
        else:
            encoded = value.encode("utf-8")
            digest.update(b"\x01")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)

    return digest.hexdigest()


# ============================================================
# STEP 1: READ ONLY QUESTION IDS
# ============================================================

log("=" * 60)
log("AG-LIVECODEBENCH-X PARTITIONING")
log("=" * 60)

if len(ORIGINAL_FILES) != 5:
    raise ValueError("Expected exactly 5 original Parquet files.")

for output in (TUNING_FILE, FINAL_FILE, REPORT_FILE):
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

reference_schema = pq.ParquetFile(
    ORIGINAL_FILES[0]
).schema_arrow

all_ids = []

log("\nSTEP 1: Reading question IDs")

for file in ORIGINAL_FILES:
    parquet = pq.ParquetFile(file)

    if not parquet.schema_arrow.equals(reference_schema):
        raise ValueError(f"Schema mismatch: {file.name}")

    table = parquet.read(columns=["question_id"])
    ids = table.column("question_id").to_pylist()

    all_ids.extend(ids)

    log(f"{file.name}: {len(ids)} problems")

if len(all_ids) != EXPECTED_TOTAL:
    raise ValueError("Unexpected total problem count.")

if any(question_id is None for question_id in all_ids):
    raise ValueError("Missing question ID.")

if len(set(all_ids)) != EXPECTED_TOTAL:
    raise ValueError("Duplicate question IDs detected.")

log(f"Total unique problems: {len(set(all_ids))}")


# ============================================================
# STEP 2: PARTITION QUESTION IDS
# ============================================================

log("\nSTEP 2: Partitioning question IDs")

shuffled_ids = sorted(all_ids)

rng = random.Random(SEED)
rng.shuffle(shuffled_ids)

tuning_ids = set(shuffled_ids[:TUNING_SIZE])
final_ids = set(shuffled_ids[TUNING_SIZE:])

log(f"Random seed: {SEED}")
log(f"Tuning problems: {len(tuning_ids)}")
log(f"Final evaluation problems: {len(final_ids)}")


# ============================================================
# STEP 3: STREAM RECORDS INTO OUTPUT FILES
# ============================================================

log("\nSTEP 3: Writing partitioned datasets")

original_hashes = {}
tuning_count = 0
final_count = 0

try:
    with pq.ParquetWriter(
        TUNING_FILE,
        reference_schema,
        compression="zstd",
        use_dictionary=False
    ) as tuning_writer, pq.ParquetWriter(
        FINAL_FILE,
        reference_schema,
        compression="zstd",
        use_dictionary=False
    ) as final_writer:

        for file in ORIGINAL_FILES:

            log(f"\nProcessing: {file.name}")

            parquet = pq.ParquetFile(file)

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE,
                use_threads=False
            ):
                table = pa.Table.from_batches(
                    [batch],
                    schema=reference_schema
                )

                record = table.to_pylist()[0]
                question_id = record["question_id"]

                original_hashes[question_id] = record_hash(
                    record
                )

                if question_id in tuning_ids:
                    tuning_writer.write_table(table)
                    tuning_count += 1

                elif question_id in final_ids:
                    final_writer.write_table(table)
                    final_count += 1

                else:
                    raise ValueError(
                        f"Unassigned problem: {question_id}"
                    )

                del record, table, batch

                processed = tuning_count + final_count

                if processed % 10 == 0:
                    log(
                        f"Processed {processed}/{EXPECTED_TOTAL}"
                    )

            gc.collect()

    log(f"\nTuning records written: {tuning_count}")
    log(f"Final records written: {final_count}")

    # ========================================================
    # STEP 4: VERIFY SAVED OUTPUTS
    # ========================================================

    log("\nSTEP 4: Verifying saved datasets")

    def verify_file(path):
        hashes = {}

        parquet = pq.ParquetFile(path)

        if not parquet.schema_arrow.equals(reference_schema):
            raise ValueError(f"Output schema mismatch: {path}")

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            use_threads=False
        ):
            record = batch.to_pylist()[0]
            question_id = record["question_id"]

            if question_id in hashes:
                raise ValueError(
                    f"Duplicate output ID: {question_id}"
                )

            hashes[question_id] = record_hash(record)

            del record, batch

        return hashes

    tuning_hashes = verify_file(TUNING_FILE)
    log("Tuning file verification completed.")

    final_hashes = verify_file(FINAL_FILE)
    log("Final evaluation file verification completed.")

    saved_tuning_ids = set(tuning_hashes)
    saved_final_ids = set(final_hashes)

    combined_hashes = {
        **tuning_hashes,
        **final_hashes
    }

    checks = {
        "Tuning contains exactly 199 problems":
            len(saved_tuning_ids) == 199,

        "Final evaluation contains exactly 300 problems":
            len(saved_final_ids) == 300,

        "No problem overlap":
            saved_tuning_ids.isdisjoint(saved_final_ids),

        "All original problems accounted for":
            saved_tuning_ids | saved_final_ids == set(all_ids),

        "Tuning IDs match planned partition":
            saved_tuning_ids == tuning_ids,

        "Final IDs match planned partition":
            saved_final_ids == final_ids,

        "All original record contents preserved":
            combined_hashes == original_hashes
    }

    log("\n" + "=" * 60)
    log("VALIDATION CHECKS")
    log("=" * 60)

    for description, passed in checks.items():
        log(f"{description}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise RuntimeError("Partition validation failed.")

except Exception:
    log("\nPARTITION FAILED.")
    log("Removing incomplete output files.")

    for output in (TUNING_FILE, FINAL_FILE):
        if output.exists():
            output.unlink()

    raise


# ============================================================
# STEP 5: FINAL REPORT
# ============================================================

log("\n" + "=" * 60)
log("FINAL PARTITION SUMMARY")
log("=" * 60)

log(f"Original problems: {EXPECTED_TOTAL}")
log(f"Random seed: {SEED}")

log("\nTUNING DATASET")
log(f"Problems: {tuning_count}")
log(f"Generations per checkpoint: {tuning_count * 4}")
log(f"Output: {TUNING_FILE}")

log("\nFINAL EVALUATION DATASET")
log(f"Problems: {final_count}")
log(f"Generations per checkpoint: {final_count * 4}")
log(f"Output: {FINAL_FILE}")

log("\nPARTITION COMPLETED SUCCESSFULLY")
log("Original dataset files were not modified.")

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nReport saved to: {REPORT_FILE}")
