import json
import re
import time
import difflib
import streamlit as st

from google import genai
from google.genai import types


# =========================================================
# CONFIGURATION
# =========================================================

# Primary model followed by backup models.
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash"
]

SUBJECTS = [
    "Operating Systems",
    "Data Structures",
    "Computer Networks",
    "Database Management Systems",
    "Digital Electronics",
    "Programming in C",
    "Algorithms",
    "Computer Organization and Architecture",
    "Software Engineering",
    "Python Programming",
    "Artificial Intelligence",
    "Machine Learning"
]

DIFFICULTIES = ["Easy", "Medium", "Hard"]


# =========================================================
# GEMINI CLIENT
# =========================================================

def get_gemini_client():

    try:
        api_key = st.secrets["GEMINI_API_KEY"]

        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Gemini API key is missing.")

        return genai.Client(
            api_key=api_key.strip()
        )

    except Exception as error:

        raise RuntimeError(
            f"Gemini authentication failed: {error}"
        )


# =========================================================
# AVAILABLE SUBJECTS
# =========================================================

def get_available_subjects():
    return SUBJECTS.copy()


# =========================================================
# AVAILABLE DIFFICULTIES
# =========================================================

def get_available_difficulties(subject=None, topic=None):
    return DIFFICULTIES.copy()


# =========================================================
# ERROR CLASSIFICATION
# =========================================================

def is_temporary_or_model_error(error):

    message = str(error).lower()

    error_codes = [
        "503",
        "429",
        "500",
        "502",
        "504",
        "404",
        "unavailable",
        "resource_exhausted",
        "deadline_exceeded",
        "not_found",
        "overloaded"
    ]

    return any(code in message for code in error_codes)


# =========================================================
# AUTOMATIC MODEL SWITCHING
# =========================================================

def generate_with_fallback(prompt, temperature=0.7):

    client = get_gemini_client()

    errors = []

    for model_index, model_name in enumerate(GEMINI_MODELS):

        # Try each model twice before switching.

        for attempt in range(2):

            try:

                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=temperature
                    )
                )

                if not response or not response.text:
                    raise ValueError(
                        f"{model_name} returned an empty response."
                    )

                # Store which model successfully generated the response.

                st.session_state["last_successful_gemini_model"] = (
                    model_name
                )

                return response

            except Exception as error:

                errors.append(
                    f"{model_name}, attempt {attempt + 1}: {error}"
                )

                if not is_temporary_or_model_error(error):
                    raise RuntimeError(
                        f"Gemini request failed: {error}"
                    )

                # Exponential backoff before retrying.

                if attempt == 0:
                    time.sleep(2)

        # If both attempts fail, move to the next model.

        if model_index < len(GEMINI_MODELS) - 1:

            continue

    error_details = "\n".join(errors)

    raise RuntimeError(
        "All Gemini models are currently unavailable.\n"
        "Please try again later.\n\n"
        f"Details:\n{error_details}"
    )


# =========================================================
# NORMALIZE QUESTIONS
# =========================================================

def normalize_question(text):

    text = str(text).lower().strip()

    text = re.sub(
        r"[^a-z0-9\s]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text


# =========================================================
# DUPLICATE QUESTION DETECTION
# =========================================================

def is_duplicate_question(new_question, previous_questions):

    normalized_new = normalize_question(new_question)

    for old_question in previous_questions:

        normalized_old = normalize_question(old_question)

        if normalized_new == normalized_old:
            return True

        similarity = difflib.SequenceMatcher(
            None,
            normalized_new,
            normalized_old
        ).ratio()

        if similarity >= 0.80:
            return True

    return False


# =========================================================
# PARSE JSON RESPONSE
# =========================================================

def parse_json_response(response):

    if response is None or not response.text:
        raise ValueError("Gemini returned an empty response.")

    text = response.text.strip()

    if text.startswith("```"):

        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text
        )

        text = re.sub(
            r"\s*```$",
            "",
            text
        )

    return json.loads(text)


# =========================================================
# GENERATE TOPICS
# =========================================================

@st.cache_data(ttl=3600)
def get_available_topics(subject):

    try:

        prompt = f"""
        You are an experienced university computer science professor.

        Generate 15 important topics for a college-level viva examination.

        SUBJECT: {subject}

        REQUIREMENTS:

        1. Topics must belong to the selected subject.
        2. Include fundamental and advanced concepts.
        3. Use short and clear topic names.
        4. Avoid duplicate topics.
        5. Include topics suitable for oral examinations.
        6. Return 15 topics whenever possible.

        Return ONLY valid JSON:

        {{
            "topics": [
                "Topic 1",
                "Topic 2",
                "Topic 3"
            ]
        }}
        """

        response = generate_with_fallback(
            prompt,
            temperature=0.7
        )

        result = parse_json_response(response)

        topics = result.get("topics", [])

        if not isinstance(topics, list):
            raise ValueError("Invalid topic list received.")

        topics = [
            topic.strip()
            for topic in topics
            if isinstance(topic, str) and topic.strip()
        ]

        topics = list(dict.fromkeys(topics))

        if not topics:
            raise ValueError("Gemini returned no valid topics.")

        return topics

    except Exception as error:

        raise RuntimeError(
            f"Topic generation failed: {error}"
        )


# =========================================================
# GENERATE AI VIVA QUESTION
# =========================================================

def generate_ai_question(
    subject,
    topic,
    difficulty,
    previous_questions=None
):

    if previous_questions is None:
        previous_questions = []

    history = [
        str(question).strip()
        for question in previous_questions
        if isinstance(question, str) and question.strip()
    ]

    history = history[-30:]

    # Generate up to five different questions.

    for attempt in range(5):

        previous_text = "\n".join(
            f"{index + 1}. {question}"
            for index, question in enumerate(history)
        )

        prompt = f"""
        You are an experienced university viva examiner.

        Generate ONE original viva question.

        SUBJECT: {subject}
        TOPIC: {topic}
        DIFFICULTY: {difficulty}

        STRICT INSTRUCTIONS:

        1. Generate exactly one question.
        2. Keep it relevant to the selected topic.
        3. Match the selected difficulty.
        4. Never repeat previous questions.
        5. Do not simply rephrase old questions.
        6. Test a different concept or application.
        7. Keep the question suitable for a college viva.
        8. Give a technically correct expected answer.
        9. Provide 4 to 7 expected concepts.
        10. Keep concepts short and suitable for evaluation.

        PREVIOUSLY ASKED QUESTIONS:

        {previous_text}

        GENERATION ATTEMPT: {attempt + 1}

        Generate a genuinely different question.

        Return ONLY valid JSON:

        {{
            "question": "Question here",
            "expected_answer": "Expected answer here",
            "expected_concepts": [
                "Concept 1",
                "Concept 2",
                "Concept 3",
                "Concept 4"
            ]
        }}
        """

        try:

            response = generate_with_fallback(
                prompt,
                temperature=0.9
            )

            result = parse_json_response(response)

            question_text = result.get("question", "")
            expected_answer = result.get("expected_answer", "")
            expected_concepts = result.get("expected_concepts", [])

            if not isinstance(question_text, str):
                continue

            if not isinstance(expected_answer, str):
                continue

            question_text = question_text.strip()
            expected_answer = expected_answer.strip()

            if not question_text or not expected_answer:
                continue

            if not isinstance(expected_concepts, list):
                continue

            expected_concepts = [
                concept.strip()
                for concept in expected_concepts
                if isinstance(concept, str) and concept.strip()
            ]

            if not 4 <= len(expected_concepts) <= 7:
                continue

            # Reject repeated questions.

            if is_duplicate_question(
                question_text,
                history
            ):

                history.append(question_text)
                continue

            return {
                "id": None,
                "subject": subject,
                "topic": topic,
                "difficulty": difficulty,
                "question": question_text,
                "expected_answer": expected_answer,
                "expected_concepts": expected_concepts,
                "source": "Gemini AI",
                "model": st.session_state.get(
                    "last_successful_gemini_model",
                    GEMINI_MODELS[0]
                )
            }

        except Exception as error:

            raise RuntimeError(
                f"Question generation failed: {error}"
            )

    raise RuntimeError(
        "Could not generate a sufficiently different question. "
        "Please try again."
    )


# =========================================================
# BACKWARD COMPATIBILITY
# =========================================================

def get_questions(subject, topic, difficulty):

    return [
        generate_ai_question(
            subject,
            topic,
            difficulty
        )
    ]


def get_random_question(subject, topic, difficulty):

    return generate_ai_question(
        subject,
        topic,
        difficulty
    )