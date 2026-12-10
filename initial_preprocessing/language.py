
import csv
import json
import re
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, Comment
from lingua import Language, LanguageDetectorBuilder


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = Path("dataset/codenet_filtered.jsonl")

DESCRIPTIONS = Path(
    r"C:\Users\Haya\Desktop\Project_CodeNet\problem_descriptions"
)

OUTPUT = Path("dataset/codenet_language_report.csv")

# Conservative screening thresholds.
# These are heuristics, not calibrated probabilities.
MIN_ENGLISH_WORDS = 35
MIN_TEXT_CHARS = 100
STRONG_ENGLISH_RATIO = 0.85
STRONG_NON_ENGLISH_RATIO = 0.20

ENGLISH_UNAVAILABLE = re.compile(
    r"english\s+(?:text|statement|version|translation)"
    r"\s+is\s+not\s+available",
    re.IGNORECASE,
)

BEGIN_ENGLISH = re.compile(
    r"<!--\s*begin\s+en\s+only\s*-->",
    re.IGNORECASE,
)

END_ENGLISH = re.compile(
    r"<!--\s*end\s+en\s+only\s*-->",
    re.IGNORECASE,
)

WORD_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

NON_LATIN_PATTERN = re.compile(
    r"[\u3040-\u30ff\u3400-\u9fff"  # Japanese / Chinese
    r"\uac00-\ud7af"                # Korean
    r"\u0400-\u052f"                # Cyrillic
    r"\u0600-\u06ff"                # Arabic
    r"\u0900-\u097f"                # Devanagari
    r"\u0e00-\u0e7f]"               # Thai
)

# Restricting to common candidates helps avoid unnecessary
# confusion between unrelated languages.
LANGUAGES = [
    Language.ENGLISH,
    Language.JAPANESE,
    Language.CHINESE,
    Language.KOREAN,
    Language.FRENCH,
    Language.GERMAN,
    Language.SPANISH,
    Language.PORTUGUESE,
    Language.ITALIAN,
    Language.RUSSIAN,
    Language.ARABIC,
    Language.INDONESIAN,
    Language.VIETNAMESE,
    Language.DUTCH,
    Language.POLISH,
    Language.TURKISH,
]

detector = (
    LanguageDetectorBuilder
    .from_languages(*LANGUAGES)
    .build()
)


# ============================================================
# DATASET
# ============================================================

def get_problem_ids():
    ids = set()

    with DATASET.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            ids.add(record["problem_id"])

    return sorted(ids)


# ============================================================
# HTML PROCESSING
# ============================================================

def repair_known_html_issue(html):
    # Repair malformed closing script tags, including the
    # one encountered in p01623.
    return re.sub(
        r"</script\s*(?=<|$)",
        "</script>",
        html,
        flags=re.IGNORECASE,
    )


def make_soup(html):
    html = repair_known_html_issue(html)

    soup = BeautifulSoup(html, "lxml")

    for element in soup.find_all(
        ["script", "style", "noscript", "template"]
    ):
        element.decompose()

    for comment in soup.find_all(
        string=lambda value: isinstance(value, Comment)
    ):
        comment.extract()

    return soup


def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip()


def extract_prose(html):
    """
    Extract explanatory prose, not sample inputs, source
    code, mathematical formulas, or section headings.
    """
    soup = make_soup(html)

    for element in soup.find_all(
        ["pre", "code", "samp", "kbd", "var",
         "math", "svg", "table"]
    ):
        element.decompose()

    paragraphs = []

    for element in soup.find_all(["p", "li"]):
        # Avoid counting nested list items twice.
        if element.name == "li" and element.find_parent("li"):
            continue

        text = normalize_text(
            element.get_text(" ", strip=True)
        )

        if text:
            paragraphs.append(text)

    return paragraphs


def extract_english_sections(html):
    """
    Inspect explicit CodeNet-style English sections.
    Preserve only actual visible content in each section.
    """
    sections = []

    starts = list(BEGIN_ENGLISH.finditer(html))

    for start in starts:
        end = END_ENGLISH.search(html, start.end())

        if end is None:
            continue

        section_html = html[start.end():end.start()]
        paragraphs = extract_prose(section_html)

        sections.extend(paragraphs)

    return sections, len(starts)


# ============================================================
# LANGUAGE ANALYSIS
# ============================================================

def english_word_count(text):
    return len(WORD_PATTERN.findall(text))


def non_latin_ratio(text):
    letters = [c for c in text if c.isalpha()]

    if not letters:
        return 0.0

    return sum(
        bool(NON_LATIN_PATTERN.search(c))
        for c in letters
    ) / len(letters)


def detect(text):
    if len(text) < MIN_TEXT_CHARS:
        return "UNKNOWN", 0.0, 0.0

    scores = detector.compute_language_confidence_values(text)

    if not scores:
        return "UNKNOWN", 0.0, 0.0

    top = scores[0]
    english_score = next(
        (
            item.value
            for item in scores
            if item.language == Language.ENGLISH
        ),
        0.0,
    )

    return (
        top.language.name,
        top.value,
        english_score,
    )


def analyze_problem(problem_id):
    path = DESCRIPTIONS / f"{problem_id}.html"

    result = {
        "problem_id": problem_id,
        "classification": "UNCERTAIN",
        "reason": "",
        "detected_language": "UNKNOWN",
        "english_score": 0.0,
        "top_score": 0.0,
        "english_words": 0,
        "non_latin_ratio": 0.0,
        "english_sections": 0,
        "explicit_english_unavailable": False,
        "text_characters": 0,
    }

    if not path.is_file():
        result["reason"] = "Missing HTML file"
        return result

    try:
        raw = path.read_bytes()

        # Let Beautiful Soup inspect encoding declarations.
        decoded = BeautifulSoup(raw, "lxml")
        html = decoded.decode()

        # Keep this evidence before HTML comments are removed.
        unavailable = bool(
            ENGLISH_UNAVAILABLE.search(html)
        )

        english_paragraphs, section_count = (
            extract_english_sections(html)
        )

        all_paragraphs = extract_prose(html)

        full_text = normalize_text(
            " ".join(all_paragraphs)
        )

        english_section_text = normalize_text(
            " ".join(english_paragraphs)
        )

        # Analyze explicit English sections separately.
        section_words = english_word_count(
            english_section_text
        )

        if section_words >= MIN_ENGLISH_WORDS:
            analysis_text = english_section_text
            used_english_section = True
        else:
            analysis_text = full_text
            used_english_section = False

        top_language, top_score, english_score = (
            detect(analysis_text)
        )

        word_count = english_word_count(analysis_text)
        foreign_ratio = non_latin_ratio(analysis_text)

        result.update({
            "detected_language": top_language,
            "english_score": round(english_score, 4),
            "top_score": round(top_score, 4),
            "english_words": word_count,
            "non_latin_ratio": round(foreign_ratio, 4),
            "english_sections": section_count,
            "explicit_english_unavailable": unavailable,
            "text_characters": len(analysis_text),
        })

        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        if not full_text:
            result["reason"] = (
                "No extractable explanatory prose"
            )

        elif used_english_section:
            if (
                top_language == "ENGLISH"
                and english_score >= STRONG_ENGLISH_RATIO
                and non_latin_ratio(
                    english_section_text
                ) < 0.10
            ):
                result["classification"] = "ENGLISH"
                result["reason"] = (
                    "Substantial explicit English section"
                )
            else:
                result["reason"] = (
                    "English-labeled section is ambiguous"
                )

        elif unavailable:
            if (
                top_language != "ENGLISH"
                and english_score <= STRONG_NON_ENGLISH_RATIO
            ):
                result["classification"] = "NON_ENGLISH"
                result["reason"] = (
                    "Explicit notice that English is "
                    "unavailable; prose is non-English"
                )
            else:
                result["reason"] = (
                    "English-unavailable notice conflicts "
                    "with detected prose"
                )

        elif section_count > 0:
            # English sections exist but contain insufficient
            # prose. Don't mistake English headings or sample
            # labels for a complete English statement.
            result["reason"] = (
                "English section exists but lacks "
                "sufficient explanatory prose"
            )

        elif (
            top_language == "ENGLISH"
            and english_score >= STRONG_ENGLISH_RATIO
            and word_count >= MIN_ENGLISH_WORDS
            and foreign_ratio < 0.10
        ):
            result["classification"] = "ENGLISH"
            result["reason"] = (
                "Substantial English explanatory prose"
            )

        elif (
            top_language not in ("ENGLISH", "UNKNOWN")
            and english_score <= STRONG_NON_ENGLISH_RATIO
            and len(analysis_text) >= MIN_TEXT_CHARS
        ):
            result["classification"] = "NON_ENGLISH"
            result["reason"] = (
                "Explanatory prose strongly classified "
                "as non-English"
            )

        else:
            result["reason"] = (
                "Language evidence is insufficient "
                "or mixed"
            )

    except Exception as exc:
        result["classification"] = "UNCERTAIN"
        result["reason"] = (
            f"Processing error: {type(exc).__name__}: {exc}"
        )

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}\n"
            "Move or rename it before running again."
        )

    problem_ids = get_problem_ids()

    print(
        f"Checking {len(problem_ids):,} unique problems...",
        flush=True,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()

    fieldnames = [
        "problem_id",
        "classification",
        "reason",
        "detected_language",
        "english_score",
        "top_score",
        "english_words",
        "non_latin_ratio",
        "english_sections",
        "explicit_english_unavailable",
        "text_characters",
    ]

    with OUTPUT.open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )
        writer.writeheader()

        for index, problem_id in enumerate(
            problem_ids, start=1
        ):
            result = analyze_problem(problem_id)
            writer.writerow(result)

            counts[result["classification"]] += 1

            if index % 100 == 0:
                print(
                    f"Processed {index:,}/{len(problem_ids):,}",
                    flush=True,
                )

    print("\nRESULTS")
    print("-" * 40)

    for classification in (
        "ENGLISH",
        "NON_ENGLISH",
        "UNCERTAIN",
    ):
        print(
            f"{classification}: "
            f"{counts[classification]:,}"
        )

    print(f"\nReport saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
