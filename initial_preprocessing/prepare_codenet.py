
from __future__ import annotations
import csv
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Configuration
ROOT = Path(__file__).resolve().parent
RAW_DATASET = Path(r"C:\Users\Haya\Desktop\Project_CodeNet")
OUTPUT = ROOT / "dataset"
FINAL_JSONL = OUTPUT / "codenet_final.jsonl"
SUMMARY_JSON = OUTPUT / "filtering_summary.json"
LANGUAGES = ("C", "C++", "Java", "Python")
EXTENSIONS = {
    "C": "c",
    "C++": "cpp",
    "Java": "java",
    "Python": "py",
}

PYTHON_ALLOWED = {
    "Python (3.4.2)",
    "Python (3.4.3)",
    "Python (3.8.2)",
    "Python3",
    "PyPy3 (2.4.0)",
    "PyPy3 (7.3.0)",
}

SEED = 42
MAX_WORKERS = 8
META = RAW_DATASET / "metadata"
DATA = RAW_DATASET / "data"
DESCRIPTIONS = RAW_DATASET / "problem_descriptions"
DUPLICATES = RAW_DATASET / "derived" / "duplicates"
SID_PATTERN = re.compile(r"s\d{9}")
PID_PATTERN = re.compile(r"p\d{5}")

# Input validation
def validate_layout():
    required = [META, DATA, DESCRIPTIONS, DUPLICATES / "identical_problem_clusters",]
    for language in LANGUAGES:
        required.append(DUPLICATES / language)

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError("Missing original CodeNet inputs:\n" + "\n".join(missing))

    metadata_files = sorted(META.glob("p[0-9][0-9][0-9][0-9][0-9].csv"))

    if not metadata_files:
        raise FileNotFoundError(f"No problem metadata files found in {META}")

    return metadata_files

# Load CodeNet outlier lists
def load_outliers():
    outliers = {}

    for language in LANGUAGES:
        directory = DUPLICATES / language
        files = sorted(directory.glob("*_accepted_outliers*"))
        if not files:
            raise FileNotFoundError(f"No accepted-outlier list for {language}")

        rejected_ids = set()
        for path in files:
            with path.open(encoding="utf-8", errors="replace",) as file:
                for line in file:
                    rejected_ids.update(SID_PATTERN.findall(line))

        outliers[language] = rejected_ids

    return outliers

# Load identical-problem groups
def identical_problem_groups():
    parent = {}

    def find(item):
        parent.setdefault(item, item)

        if parent[item] != item:
            parent[item] = find(parent[item])

        return parent[item]

    path = DUPLICATES / "identical_problem_clusters"
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            ids = sorted(set(PID_PATTERN.findall(line)))
            if len(ids) <= 1:
                continue

            first = ids[0]
            for other in ids[1:]:
                parent[find(other)] = find(first)

    groups = defaultdict(set)
    for pid in list(parent):
        groups[find(pid)].add(pid)

    return list(groups.values())

# Remove duplicate solutions
def deduplicate_with_clusters(pid, language, eligible):
    path = (DUPLICATES / language / "clusters" / f"{pid}-clusters")
    if not path.is_file():
        return eligible, False

    grouped = set()
    chosen = set()
    cluster = []

    def finish_cluster():
        if not cluster:
            return

        members = set(cluster).intersection(eligible)
        grouped.update(members)
        if members:
            chosen.add(min(members))

        cluster.clear()

    with path.open(encoding="utf-8", errors="replace",) as file:
        for line in file:
            line = line.strip()
            if not line:
                finish_cluster()
                continue

            match = SID_PATTERN.search(line.split(":", 1)[0])
            if match:
                cluster.append(match.group())

    finish_cluster()
    chosen.update(set(eligible) - grouped)
    return {
        sid: eligible[sid]
        for sid in sorted(chosen)
    }, True

# Process one problem
def process_problem(metadata_path, outliers):
    pid = metadata_path.stem
    rejections = Counter()
    missing_clusters = Counter()
    python_labels = Counter()
    accepted_languages = set()

    accepted = {
        language: []
        for language in LANGUAGES
    }

    with metadata_path.open(newline="", encoding="utf-8-sig",) as file:
        for row in csv.DictReader(file):
            language = row.get("language", "")

            if (language in LANGUAGES and row.get("status", "") == "Accepted"):
                accepted[language].append(row)
                accepted_languages.add(language)

    if not all(accepted.values()):
        rejections["problems_missing_accepted_language"] += 1
        return (pid, None, rejections, missing_clusters, python_labels, accepted_languages, False,)

    description = DESCRIPTIONS / f"{pid}.html"

    if (not description.is_file() or description.stat().st_size == 0):
        rejections["problems_missing_or_empty_description"] += 1
        return (pid, None, rejections, missing_clusters, python_labels, accepted_languages, True,)

    per_language = {}
    for language in LANGUAGES:
        eligible = {}

        for row in accepted[language]:
            sid = row.get("submission_id", "")
            original = row.get("original_language", "").strip()

            if language == "Python":
                python_labels[original] += 1

            if not SID_PATTERN.fullmatch(sid):
                rejections[f"{language}:invalid_submission_id"] += 1
                continue

            if (language == "Python" and original not in PYTHON_ALLOWED):
                rejections[f"Python:excluded_version:{original}"] += 1
                continue

            if sid in outliers[language]:
                rejections[f"{language}:accepted_outlier"] += 1
                continue

            extension = row.get("filename_ext", "").lstrip(".")

            if extension != EXTENSIONS[language]:
                rejections[f"{language}:wrong_extension"] += 1
                continue

            eligible[sid] = {
                "original_language": original,
                "extension": extension,
            }

        distinct, clusters_present = deduplicate_with_clusters(pid, language, eligible)

        if not clusters_present:
            missing_clusters[language] += 1

        rejections[f"{language}:cluster_duplicates"] += len(eligible) - len(distinct)
        per_language[language] = distinct

    return (pid, per_language, rejections, missing_clusters, python_labels, accepted_languages, True,)

# Validate source files for final candidates
def validate_source(pid, language, sid, info):
    path = (DATA / pid / language / f"{sid}.{info['extension']}")

    try:
        if not path.is_file():
            return None
        if path.stat().st_size == 0:
            return None
    except OSError:
        return None
    return path

def select_valid_solutions(pid, language, candidates, target, seed):
    ids = sorted(candidates)
    rng = random.Random(seed)
    rng.shuffle(ids)
    selected = []
    missing = 0

    for sid in ids:
        info = candidates[sid]
        path = validate_source(pid, language, sid, info,)

        if path is None:
            missing += 1
            continue

        selected.append((sid, info, path))
        if len(selected) >= target:
            break

    return selected, missing

# Write one problem's balanced records
def build_problem_records(pid, per_language):
    problem_seed = SEED + int(pid[1:])
    counts = [len(per_language[language]) for language in LANGUAGES]

    if not all(counts):
        return [], 0, Counter(), Counter()

    target = min(counts)
    selected = {}
    missing_sources = Counter()

    for index, language in enumerate(LANGUAGES):
        chosen, missing = select_valid_solutions(pid, language, per_language[language], target, problem_seed + index,)
        selected[language] = chosen
        missing_sources[language] += missing

    final_count = min(
        len(selected[language])
        for language in LANGUAGES
    )

    if final_count == 0:
        return [], 0, missing_sources, Counter()
    records = []
    replacement_counts = Counter()

    for language in LANGUAGES:
        for sid, info, path in selected[language][:final_count]:
            raw = path.read_bytes()

            try:
                code = raw.decode("utf-8")
            except UnicodeDecodeError:
                code = raw.decode("utf-8", errors="replace",)
                replacement_counts[language] += 1

            if not code.strip():
                raise ValueError(
                    f"Whitespace-only source file: {path}"
                )

            records.append({
                "problem_id": pid,
                "language": language,
                "submission_id": sid,
                "original_language": info["original_language"],
                "code": code,
            })

    return (
        records,
        final_count,
        missing_sources,
        replacement_counts,
    )

# Main pipeline
def main():
    metadata_files = validate_layout()
    OUTPUT.mkdir(parents=True, exist_ok=True,)
    outliers = load_outliers()
    rejections = Counter()
    missing_clusters = Counter()
    python_labels = Counter()
    accepted_problem_counts = Counter()
    problem_data = {}
    shared_problems = 0
    print("Filtering original CodeNet metadata...", flush=True,)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = executor.map(lambda path: process_problem(path, outliers), metadata_files,)
        for index, result in enumerate(results, 1):
            (
                pid,
                per_language,
                local_rejections,
                local_missing,
                local_python_labels,
                accepted_languages,
                shared,
            ) = result

            rejections.update(local_rejections)
            missing_clusters.update(local_missing)
            python_labels.update(local_python_labels)

            for language in accepted_languages:
                accepted_problem_counts[language] += 1

            if shared:
                shared_problems += 1

            if per_language is not None:
                problem_data[pid] = per_language

            if index % 250 == 0:
                print(
                    f"  {index:,}/{len(metadata_files):,} metadata files",
                    flush=True,
                )

    # --------------------------------------------------------
    # Remove identical problems
    # --------------------------------------------------------

    removed = set()

    for group in identical_problem_groups():
        candidates = sorted(
            group.intersection(problem_data)
        )

        if len(candidates) < 2:
            continue

        winner = min(
            candidates,
            key=lambda pid: (
                -int(
                    all(
                        problem_data[pid][language]
                        for language in LANGUAGES
                    )
                ),
                -min(
                    len(problem_data[pid][language])
                    for language in LANGUAGES
                ),
                pid,
            ),
        )

        removed.update(
            set(candidates) - {winner}
        )

    for pid in removed:
        del problem_data[pid]

    rejections[
        "duplicate_problem_ids_removed"
    ] = len(removed)

    usable = {
        pid: data
        for pid, data in problem_data.items()
        if all(
            data[language]
            for language in LANGUAGES
        )
    }

    rejections[
        "problems_missing_language_after_filtering"
    ] = len(problem_data) - len(usable)

    # --------------------------------------------------------
    # Build and write balanced JSONL
    # --------------------------------------------------------

    totals = Counter()
    replacement_counts = Counter()

    final_problem_count = 0

    print(
        "Selecting and writing balanced solutions...",
        flush=True,
    )

    with FINAL_JSONL.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as output_file:

        # Ordered output, independent of thread completion order.
        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            results = executor.map(
                lambda item: build_problem_records(
                    item[0],
                    item[1],
                ),
                sorted(usable.items()),
            )

            for index, result in enumerate(results, 1):
                (
                    records,
                    balanced_count,
                    missing_sources,
                    replacements,
                ) = result

                for language, count in missing_sources.items():
                    rejections[
                        f"{language}:missing_or_empty_source"
                    ] += count

                replacement_counts.update(replacements)

                if balanced_count == 0:
                    rejections[
                        "problems_missing_language_after_source_validation"
                    ] += 1
                    continue

                final_problem_count += 1

                for record in records:
                    output_file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                        ) + "\n"
                    )

                    totals[record["language"]] += 1

                if index % 250 == 0:
                    print(
                        f"  {index:,}/{len(usable):,} problems",
                        flush=True,
                    )

    if len({
        totals[language]
        for language in LANGUAGES
    }) != 1:
        raise RuntimeError(
            f"Language balancing failed: {dict(totals)}"
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {
        "source": "Original IBM Project CodeNet",
        "languages": list(LANGUAGES),
        "metadata_problems": len(metadata_files),
        "problems_with_accepted_submissions_per_language": dict(
            accepted_problem_counts
        ),
        "shared_accepted_problems_before_filters": shared_problems,
        "final_problem_count": final_problem_count,
        "final_solutions_per_language": dict(totals),
        "final_total_solutions": sum(totals.values()),
        "python_allowed_versions": sorted(PYTHON_ALLOWED),
        "observed_python_version_labels": dict(
            sorted(python_labels.items())
        ),
        "rejection_counts": dict(
            sorted(rejections.items())
        ),
        "missing_cluster_files_per_language": dict(
            missing_clusters
        ),
        "non_utf8_source_files_replaced_per_language": dict(
            replacement_counts
        ),
        "selection_rule": "Seeded random selection after deduplication",
        "random_seed": SEED,
        "max_workers": MAX_WORKERS,
        "outputs": [
            FINAL_JSONL.name,
            SUMMARY_JSON.name,
        ],
        "limitations": [
            "CodeNet duplicate clusters are used as supplied.",
            "Cross-benchmark overlap is not checked.",
        ],
    }

    SUMMARY_JSON.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        f"\nFinal problems: {final_problem_count:,}"
    )

    for language in LANGUAGES:
        print(
            f"{language}: {totals[language]:,} solutions"
        )

    print(
        f"Total: {sum(totals.values()):,} solutions"
    )

    print(
        f"Saved: {FINAL_JSONL}"
    )

    print(
        f"Saved: {SUMMARY_JSON}"
    )


if __name__ == "__main__":
    main()
