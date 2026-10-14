import json
import random
from pathlib import Path


# =====================================================
# PROJECT PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "questions.json"


# =====================================================
# NORMALIZE TEXT
# =====================================================

def normalize_text(value):
    """Normalize text for reliable comparison."""

    if value is None:
        return ""

    return " ".join(str(value).strip().lower().split())


# =====================================================
# LOAD QUESTIONS
# =====================================================

def load_questions():
    """Load all questions from the JSON database."""

    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Question database not found: {QUESTIONS_FILE}"
        )

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError(
            "questions.json must contain a list of questions."
        )

    return questions


# =====================================================
# GET AVAILABLE SUBJECTS
# =====================================================

def get_available_subjects():
    """Return all unique subjects in the question database."""

    questions = load_questions()

    subjects = {
        question.get("subject", "").strip()
        for question in questions
        if question.get("subject")
    }

    return sorted(subjects)


# =====================================================
# GET AVAILABLE TOPICS
# =====================================================

def get_available_topics(subject=None):
    """Return topics, optionally filtered by subject."""

    questions = load_questions()

    topics = set()

    for question in questions:

        question_subject = normalize_text(
            question.get("subject")
        )

        if (
            subject is None
            or question_subject == normalize_text(subject)
        ):

            topic = question.get("topic", "").strip()

            if topic:
                topics.add(topic)

    return sorted(topics)


# =====================================================
# GET AVAILABLE DIFFICULTIES
# =====================================================

def get_available_difficulties(subject=None, topic=None):
    """Return available difficulty levels for the selection."""

    questions = load_questions()

    difficulties = set()

    for question in questions:

        if subject is not None:

            if normalize_text(
                question.get("subject")
            ) != normalize_text(subject):
                continue

        if topic is not None:

            if normalize_text(
                question.get("topic")
            ) != normalize_text(topic):
                continue

        difficulty = question.get("difficulty", "").strip()

        if difficulty:
            difficulties.add(difficulty)

    return sorted(difficulties)


# =====================================================
# FILTER QUESTIONS
# =====================================================

def get_questions(subject, topic, difficulty):
    """Return questions matching all three selected filters."""

    questions = load_questions()

    matching_questions = []

    selected_subject = normalize_text(subject)
    selected_topic = normalize_text(topic)
    selected_difficulty = normalize_text(difficulty)

    for question in questions:

        question_subject = normalize_text(
            question.get("subject")
        )

        question_topic = normalize_text(
            question.get("topic")
        )

        question_difficulty = normalize_text(
            question.get("difficulty")
        )

        if (
            question_subject == selected_subject
            and question_topic == selected_topic
            and question_difficulty == selected_difficulty
        ):

            matching_questions.append(question)

    return matching_questions


# =====================================================
# GENERATE RANDOM QUESTION
# =====================================================

def get_random_question(subject, topic, difficulty):
    """Return one random question matching the selection."""

    matching_questions = get_questions(
        subject,
        topic,
        difficulty
    )

    if not matching_questions:
        return None

    return random.choice(matching_questions)