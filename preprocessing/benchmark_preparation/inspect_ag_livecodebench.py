
from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter

# Dataset location
DATASET_DIR = Path(
    r"E:\CurrLearning V3\Datasets\Ag-LiveCodeBench-X"
)

OUTPUT_FILE = DATASET_DIR / "dataset_inspection_report.txt"

files = sorted(DATASET_DIR.glob("test-*.parquet"))

if len(files) != 5:
    raise ValueError(
        f"Expected 5 Parquet files, found {len(files)}"
    )

total_rows = 0
all_ids = []
schemas = []

report = []

def log(text=""):
    print(text)
    report.append(str(text))


log("=" * 60)
log("AG-LIVECODEBENCH-X DATASET INSPECTION")
log("=" * 60)

# Inspect each Parquet shard
for file in files:
    parquet = pq.ParquetFile(file)

    rows = parquet.metadata.num_rows
    total_rows += rows

    schemas.append(parquet.schema_arrow)

    log(f"\nFILE: {file.name}")
    log(f"Rows: {rows:,}")
    log(f"Row groups: {parquet.metadata.num_row_groups}")
    log(f"Columns: {parquet.schema_arrow.names}")

    # Read only question IDs
    table = parquet.read(columns=["question_id"])
    ids = table.column("question_id").to_pylist()

    all_ids.extend(ids)

# Overall statistics
id_counts = Counter(all_ids)
unique_ids = set(all_ids)

log("\n" + "=" * 60)
log("1. DATASET OVERVIEW")
log("=" * 60)

log(f"Total Parquet files: {len(files)}")
log(f"Total rows: {total_rows:,}")
log(f"Unique question IDs: {len(unique_ids):,}")
log(f"Duplicate question ID occurrences: "
    f"{sum(count - 1 for count in id_counts.values() if count > 1):,}")

log("\n" + "=" * 60)
log("2. SCHEMA VALIDATION")
log("=" * 60)

reference_schema = schemas[0]

for i, schema in enumerate(schemas, 1):
    matches = schema.equals(reference_schema)
    log(f"File {i} schema matches first file: "
        f"{'PASS' if matches else 'FAIL'}")

log("\nDataset schema:")
log(reference_schema)

# Inspect one sample without printing private test contents
log("\n" + "=" * 60)
log("3. SAMPLE RECORD INSPECTION")
log("=" * 60)

first_file = pq.ParquetFile(files[0])
sample = first_file.read_row_group(0).slice(0, 1)

sample_dict = sample.to_pylist()[0]

for column, value in sample_dict.items():
    if column == "private_test_cases":
        log(f"\n{column}:")
        log(f"Python type: {type(value).__name__}")

        if isinstance(value, dict):
            log(f"Keys: {list(value.keys())}")
        elif isinstance(value, list):
            log(f"Number of entries: {len(value)}")
            if value:
                log(f"First entry type: "
                    f"{type(value[0]).__name__}")
                if isinstance(value[0], dict):
                    log(f"First entry keys: "
                        f"{list(value[0].keys())}")

    elif column == "question_content":
        log(f"\n{column}:")
        log(f"Python type: {type(value).__name__}")
        log(f"Character count: {len(value) if value else 0}")
        log(f"Preview: {str(value)[:300]}")

    else:
        log(f"\n{column}: {value}")

log("\n" + "=" * 60)
log("4. QUESTION ID SAMPLE")
log("=" * 60)

for question_id in sorted(unique_ids, key=str)[:20]:
    log(str(question_id))

log("\n" + "=" * 60)
log("INSPECTION COMPLETED")
log("=" * 60)

OUTPUT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nReport saved to: {OUTPUT_FILE}")
