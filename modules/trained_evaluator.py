import os
import re
import joblib
import numpy as np

from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. MODEL PATH
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "answer_scoring_model.pkl"
)


# =========================================================
# 2. LOAD TRAINED MODEL
# =========================================================

@lru_cache(maxsize=1)
def load_evaluator():

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    saved_data = joblib.load(MODEL_PATH)

    regression_model = saved_data["model"]

    embedding_model_name = saved_data["embedding_model"]

    embedding_model = SentenceTransformer(
        embedding_model_name
    )

    return regression_model, embedding_model


# =========================================================
# 3. WORD OVERLAP
# =========================================================

def calculate_word_overlap(expected, student):

    expected_words = set(
        re.findall(r"\b\w+\b", expected.lower())
    )

    student_words = set(
        re.findall(r"\b\w+\b", student.lower())
    )

    if not expected_words:
        return 0.0

    common_words = expected_words.intersection(
        student_words
    )

    return len(common_words) / len(expected_words)


# =========================================================
# 4. FEATURE EXTRACTION
# =========================================================

def extract_answer_features(
    expected,
    student,
    embedding_model
):

    expected_embedding = embedding_model.encode(
        [expected],
        convert_to_numpy=True
    )

    student_embedding = embedding_model.encode(
        [student],
        convert_to_numpy=True
    )

    semantic_similarity = cosine_similarity(
        expected_embedding,
        student_embedding
    )[0][0]

    word_overlap = calculate_word_overlap(
        expected,
        student
    )

    expected_length = max(
        len(expected.split()),
        1
    )

    student_length = len(student.split())

    length_ratio = min(
        student_length / expected_length,
        2
    )

    features = np.array([[
        semantic_similarity,
        word_overlap,
        length_ratio
    ]])

    return (
        features,
        semantic_similarity,
        word_overlap
    )


# =========================================================
# 5. EVALUATE STUDENT ANSWER
# =========================================================

def evaluate_trained_answer(
    expected_answer,
    student_answer
):

    expected_answer = str(expected_answer).strip()

    student_answer = str(student_answer).strip()

    if not expected_answer:

        raise ValueError(
            "Expected answer cannot be empty."
        )

    if not student_answer:

        return {
            "score": 0.0,
            "semantic_similarity": 0.0,
            "word_overlap": 0.0,
            "status": "No answer provided"
        }

    regression_model, embedding_model = load_evaluator()

    (
        features,
        semantic_similarity,
        word_overlap
    ) = extract_answer_features(
        expected_answer,
        student_answer,
        embedding_model
    )

    predicted_score = regression_model.predict(
        features
    )[0]

    predicted_score = float(
        np.clip(predicted_score, 0, 100)
    )

    return {

        "score": round(
            predicted_score,
            2
        ),

        "semantic_similarity": round(
            float(semantic_similarity) * 100,
            2
        ),

        "word_overlap": round(
            float(word_overlap) * 100,
            2
        ),

        "status": "Evaluated successfully"
    }


# =========================================================
# 6. TECHNICAL CONCEPT DICTIONARY
# =========================================================

CONCEPT_DICTIONARY = {

    # PROCESS AND THREADS

    "process": [
        "process",
        "processes"
    ],

    "thread": [
        "thread",
        "threads"
    ],

    "program": [
        "program",
        "programs"
    ],

    "program counter": [
        "program counter"
    ],

    "process management": [
        "process management"
    ],

    "thread management": [
        "thread management"
    ],

    "process synchronization": [
        "process synchronization"
    ],

    "context switching": [
        "context switching",
        "context switch"
    ],

    "inter-process communication (IPC)": [
        "inter-process communication",
        "inter process communication",
        "ipc"
    ],

    "critical section": [
        "critical section"
    ],

    "mutual exclusion": [
        "mutual exclusion"
    ],

    # MEMORY MANAGEMENT

    "memory": [
        "memory"
    ],

    "memory management": [
        "memory management"
    ],

    "virtual memory": [
        "virtual memory"
    ],

    "address space": [
        "address space",
        "same address space",
        "shared address space"
    ],

    "isolated memory space": [
        "isolated memory space",
        "separate memory space",
        "own memory space",
        "separate memory",
        "own separate memory"
    ],

    "shared memory": [
        "shared memory",
        "share memory",
        "sharing memory",
        "memory sharing"
    ],

    "heap memory": [
        "heap memory"
    ],

    "heap": [
        "heap"
    ],

    "stack": [
        "stack"
    ],

    "private stack": [
        "private stack",
        "own stack",
        "own private stack"
    ],

    "data segment": [
        "data segment",
        "data segments"
    ],

    "global variables": [
        "global variable",
        "global variables"
    ],

    "paging": [
        "paging"
    ],

    "segmentation": [
        "segmentation"
    ],

    "page fault": [
        "page fault",
        "page faults"
    ],

    "page replacement": [
        "page replacement"
    ],

    "thrashing": [
        "thrashing"
    ],

    # CPU AND SCHEDULING

    "cpu scheduling": [
        "cpu scheduling",
        "processor scheduling"
    ],

    "scheduler": [
        "scheduler",
        "schedulers"
    ],

    "algorithm": [
        "algorithm",
        "algorithms"
    ],

    "execution": [
        "execution"
    ],

    "interrupt": [
        "interrupt",
        "interrupts"
    ],

    # OPERATING SYSTEM CONCEPTS

    "operating system": [
        "operating system",
        "operating systems"
    ],

    "kernel": [
        "kernel"
    ],

    "deadlock": [
        "deadlock"
    ],

    "semaphore": [
        "semaphore",
        "semaphores"
    ],

    "mutex": [
        "mutex"
    ],

    "resource allocation": [
        "resource allocation"
    ],

    "synchronization": [
        "synchronization"
    ],

    "fragmentation": [
        "fragmentation"
    ],

    "cache": [
        "cache"
    ],

    "registers": [
        "register",
        "registers"
    ],

    "open files": [
        "open files",
        "file descriptors"
    ],

    "file management": [
        "file management"
    ],

    "data exchange": [
        "data exchange",
        "exchange data"
    ],

    "throughput": [
        "throughput"
    ],

    "binary": [
        "binary"
    ],

    "database": [
        "database",
        "databases"
    ],

    "compiler": [
        "compiler",
        "compilers"
    ],

    "architecture": [
        "architecture"
    ]
}


# =========================================================
# 7. TEXT NORMALIZATION
# =========================================================

def normalize_concept_text(text):

    text = str(text).lower()

    text = text.replace("-", " ")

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
# 8. EXTRACT TECHNICAL CONCEPTS
# =========================================================

def extract_technical_concepts(text):

    text = normalize_concept_text(text)

    detected_concepts = set()

    for concept, aliases in CONCEPT_DICTIONARY.items():

        for alias in aliases:

            normalized_alias = normalize_concept_text(
                alias
            )

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(normalized_alias)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, text):

                detected_concepts.add(concept)

                break

    return detected_concepts


# =========================================================
# 9. GENERATE CONCEPT-BASED FEEDBACK
# =========================================================

def generate_concept_feedback(
    expected_answer,
    student_answer
):

    expected_answer = str(expected_answer).strip()

    student_answer = str(student_answer).strip()

    if not expected_answer:

        return {
            "correct_concepts": [],
            "missing_concepts": [],
            "improvement_suggestions": (
                "Expected answer is unavailable."
            )
        }

    if not student_answer:

        return {
            "correct_concepts": [],
            "missing_concepts": [],
            "improvement_suggestions": (
                "Please provide an answer before evaluation."
            )
        }

    # Extract concepts from both answers

    expected_concepts = extract_technical_concepts(
        expected_answer
    )

    student_concepts = extract_technical_concepts(
        student_answer
    )

    # Find matching concepts

    matched_concepts = (
        expected_concepts.intersection(
            student_concepts
        )
    )

    # Find missing concepts

    missing_concepts = (
        expected_concepts.difference(
            student_concepts
        )
    )

    # Correct concept output

    if matched_concepts:

        correct_feedback = sorted(
            concept.title()
            for concept in matched_concepts
        )

    else:

        correct_feedback = [
            "No matching technical concepts identified."
        ]

    # Missing concept output

    if missing_concepts:

        missing_feedback = sorted(
            concept.title()
            for concept in missing_concepts
        )

        improvement = (
            "Your answer is missing some important "
            "technical concepts. Include the missing "
            "concepts and explain their importance "
            "to improve your answer."
        )

    else:

        missing_feedback = [
            "No major missing technical concepts detected."
        ]

        improvement = (
            "Good work! Your answer includes the identified "
            "technical concepts. Try adding clear explanations "
            "and examples to make it more complete."
        )

    return {

        "correct_concepts": correct_feedback,

        "missing_concepts": missing_feedback,

        "improvement_suggestions": improvement
    }