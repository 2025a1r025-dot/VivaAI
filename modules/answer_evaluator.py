import json
import re
from pathlib import Path


# =========================================================
# QUESTION DATABASE
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "questions.json"


def normalize_text(text):
    """
    Normalize text for comparison.
    Convert to lowercase and remove unnecessary punctuation.
    """

    text = str(text or "").lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =========================================================
# LOAD QUESTION DATABASE
# =========================================================

def load_question_bank():
    """
    Load questions from questions.json.
    """

    if not QUESTIONS_FILE.exists():
        return []

    try:

        with open(
            QUESTIONS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            questions = json.load(file)

        if isinstance(questions, list):
            return questions

        return []

    except (json.JSONDecodeError, OSError):

        return []


# =========================================================
# FIND QUESTION DETAILS
# =========================================================

def get_question_details(question):
    """
    Retrieve expected concepts and expected answer.

    Supports both dictionary questions and question strings.
    """

    if isinstance(question, dict):

        question_text = question.get(
            "question",
            ""
        )

        expected_answer = question.get(
            "expected_answer",
            ""
        )

        expected_concepts = question.get(
            "expected_concepts",
            []
        )

        # Use the question database if the dictionary
        # does not contain expected concepts.
        if not expected_concepts:

            bank = load_question_bank()

            for item in bank:

                if normalize_text(
                    item.get("question", "")
                ) == normalize_text(question_text):

                    expected_answer = (
                        expected_answer
                        or item.get("expected_answer", "")
                    )

                    expected_concepts = item.get(
                        "expected_concepts",
                        []
                    )

                    break

        return (
            question_text,
            expected_answer,
            expected_concepts
        )

    question_text = str(question or "")

    bank = load_question_bank()

    for item in bank:

        stored_question = item.get(
            "question",
            ""
        )

        if normalize_text(
            stored_question
        ) == normalize_text(question_text):

            return (
                stored_question,
                item.get("expected_answer", ""),
                item.get("expected_concepts", [])
            )

    return (
        question_text,
        "",
        []
    )


# =========================================================
# CONCEPT MATCHING
# =========================================================

def concept_is_present(concept, student_answer):
    """
    Check whether a concept is present in the student's answer.

    Supports exact phrase matching and selected common
    variations of technical terms.
    """

    concept_normalized = normalize_text(concept)

    answer_normalized = normalize_text(student_answer)

    if not concept_normalized:
        return False

    # Exact phrase match.
    if re.search(
        r"\b" + re.escape(concept_normalized) + r"\b",
        answer_normalized
    ):

        return True

    # Common variations and abbreviations.
    aliases = {
        "linear data structure": [
            "linear structure"
        ],
        "nodes": [
            "node"
        ],
        "pointer": [
            "pointers"
        ],
        "reference": [
            "references"
        ],
        "program in execution": [
            "program in execution",
            "program being executed"
        ],
        "shared memory": [
            "memory shared",
            "share memory",
            "share the same memory"
        ],
        "ready queue": [
            "queue of ready processes"
        ],
        "cpu": [
            "processor",
            "central processing unit"
        ],
        "lifo": [
            "last in first out",
            "last in first out principle"
        ],
        "fifo": [
            "first in first out",
            "first in first out principle"
        ]
    }

    for alias in aliases.get(
        concept_normalized,
        []
    ):

        alias_normalized = normalize_text(alias)

        if re.search(
            r"\b" + re.escape(alias_normalized) + r"\b",
            answer_normalized
        ):

            return True

    # For multiword concepts, allow partial matching
    # when most meaningful words are present.
    words = concept_normalized.split()

    if len(words) >= 2:

        meaningful_words = [
            word for word in words
            if len(word) > 2
        ]

        if meaningful_words:

            matched_words = sum(
                1
                for word in meaningful_words
                if re.search(
                    r"\b" + re.escape(word) + r"\b",
                    answer_normalized
                )
            )

            if (
                matched_words / len(meaningful_words)
                >= 0.75
            ):

                return True

    return False


# =========================================================
# EVALUATE ANSWER
# =========================================================

def evaluate_answer(question, student_answer):
    """
    Evaluate a student's answer against expected concepts.

    Returns:
        score: Score out of 100
        matched_concepts: Concepts found in the answer
        missing_concepts: Concepts not found
        concept_coverage: Percentage of concepts matched
        feedback: Feedback based on the result
    """

    # Get expected information from the question bank.
    (
        question_text,
        expected_answer,
        expected_concepts
    ) = get_question_details(question)

    # Validate the student's answer.
    if not isinstance(student_answer, str):

        student_answer = str(
            student_answer or ""
        )

    student_answer = student_answer.strip()

    if not student_answer:

        return {
            "score": 0,
            "matched_concepts": [],
            "missing_concepts": expected_concepts,
            "concept_coverage": 0,
            "feedback": (
                "No answer was provided. Please try again."
            )
        }

    # Normalize expected concepts.
    if isinstance(expected_concepts, str):

        expected_concepts = [
            expected_concepts
        ]

    if not isinstance(expected_concepts, list):

        expected_concepts = []

    # Remove empty concepts and duplicates.
    cleaned_concepts = []

    seen_concepts = set()

    for concept in expected_concepts:

        concept_text = str(
            concept or ""
        ).strip()

        normalized = normalize_text(
            concept_text
        )

        if normalized and normalized not in seen_concepts:

            cleaned_concepts.append(
                concept_text
            )

            seen_concepts.add(
                normalized
            )

    expected_concepts = cleaned_concepts

    # -----------------------------------------------------
    # MATCH EXPECTED CONCEPTS
    # -----------------------------------------------------

    matched_concepts = []

    missing_concepts = []

    for concept in expected_concepts:

        if concept_is_present(
            concept,
            student_answer
        ):

            matched_concepts.append(
                concept
            )

        else:

            missing_concepts.append(
                concept
            )

    # -----------------------------------------------------
    # SCORE CALCULATION
    # -----------------------------------------------------

    total_concepts = len(
        expected_concepts
    )

    if total_concepts == 0:

        return {
            "score": 0,
            "matched_concepts": [],
            "missing_concepts": [],
            "concept_coverage": 0,
            "feedback": (
                "No expected concepts were found for this question. "
                "Check that the question exists in questions.json "
                "and contains an expected_concepts list."
            )
        }

    coverage = (
        len(matched_concepts) / total_concepts
    )

    # Score is out of 100.
    score = round(
        coverage * 100
    )

    concept_coverage = round(
        coverage * 100,
        1
    )

    # -----------------------------------------------------
    # FEEDBACK
    # -----------------------------------------------------

    if score >= 90:

        feedback = (
            "Excellent answer! You covered nearly all the "
            "expected concepts. Keep up the good work."
        )

    elif score >= 70:

        feedback = (
            "Very good answer! You covered most important "
            "concepts. Review the missing concepts to improve further."
        )

    elif score >= 50:

        feedback = (
            "Good attempt, but some important concepts are missing. "
            "Review the expected answer and try again."
        )

    elif score >= 30:

        feedback = (
            "Your answer is partially correct. Include more "
            "important concepts and explain them clearly."
        )

    else:

        feedback = (
            "Your answer needs improvement. Review the topic "
            "and try to include the main concepts."
        )

    # -----------------------------------------------------
    # RETURN RESULTS
    # -----------------------------------------------------

    return {
        "score": score,
        "matched_concepts": matched_concepts,
        "missing_concepts": missing_concepts,
        "concept_coverage": concept_coverage,
        "feedback": feedback
    }