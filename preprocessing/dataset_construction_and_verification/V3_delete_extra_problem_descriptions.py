import json
from pathlib import Path

DESC_DIR = Path(r"D:\Curr Learning V1 and V2\Final Problem Desc")
DATASET_DIR = Path(r"E:\CurrLearning V3\Datasets\Codenet")

EXTRA_IDS = set("""
p00360
p00650
p00841
p00865
p00971
p01107
p01213
p01421
p01422
p01702
p01945
p01969
p02004
p02250
p02308
p02330
p02353
p02365
p02475
p02476
p02560
p02564
p02581
p02605
p02666
p02822
p02826
p02840
p02931
p02938
p02942
p02962
p03065
p03098
p03375
p03441
p03453
p03454
p03461
p03510
p03514
p03527
p03554
p03580
p03620
p03642
p03690
p03704
p03832
p03867
p03879
p03881
p03898
p03913
p04003
p04024
""".split())

DATASET_FILES = [
    DATASET_DIR / "V3_codenet_train.jsonl",
    DATASET_DIR / "V3_codenet_tune_val.jsonl",
    DATASET_DIR / "V3_codenet_train_val.jsonl",
]

# Verify folder and expected number of extra IDs.
assert DESC_DIR.is_dir(), f"Folder not found: {DESC_DIR}"
assert len(EXTRA_IDS) == 56

# Safety check: ensure none of the extra IDs are required.
required_ids = set()

for dataset_file in DATASET_FILES:
    with dataset_file.open(encoding="utf-8") as f:
        for line in f:
            required_ids.add(json.loads(line)["problem_id"])

assert len(required_ids) == 1351

overlap = EXTRA_IDS & required_ids

if overlap:
    raise RuntimeError(
        f"Deletion aborted. Required problems in deletion list: "
        f"{sorted(overlap)}"
    )

print("Dataset safety check: PASS")

# Locate files matching the explicitly listed IDs.
files_to_delete = [
    path for path in DESC_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() == ".html"
    and path.stem in EXTRA_IDS
]

found_ids = {path.stem for path in files_to_delete}
not_found = EXTRA_IDS - found_ids

print(f"\nExtra problem IDs: {len(EXTRA_IDS)}")
print(f"Matching HTML files: {len(files_to_delete)}")
print(f"Extra IDs not found: {len(not_found)}")

if not_found:
    for pid in sorted(not_found):
        print(f"NOT FOUND: {pid}")

print("\nFILES TO DELETE")
for path in sorted(files_to_delete):
    print(path)

if not files_to_delete:
    print("\nNo matching files to delete.")
    raise SystemExit

# Require confirmation before permanent deletion.
confirmation = input("\nType DELETE to confirm: ")

if confirmation != "DELETE":
    print("Deletion cancelled. No files modified.")
    raise SystemExit

# Delete matching files.
deleted = 0
failed = 0

for path in sorted(files_to_delete):
    try:
        path.unlink()
        deleted += 1
        print(f"DELETED: {path.name}")
    except OSError as error:
        failed += 1
        print(f"FAILED: {path.name} - {error}")

print("\nDELETION SUMMARY")
print("-" * 50)
print(f"Files deleted: {deleted}")
print(f"Deletion failures: {failed}")
print(f"Extra IDs not found: {len(not_found)}")