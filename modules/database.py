import os
import sqlite3
import json
from datetime import datetime


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_DIR = os.path.join(BASE_DIR, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "vivaai.db")


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

def get_connection():

    os.makedirs(DATABASE_DIR, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# 3. INITIALIZE DATABASE
# ==========================================

def initialize_database():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT,
            topic TEXT,
            difficulty TEXT,
            question TEXT,
            student_answer TEXT,
            expected_answer TEXT,
            overall_score REAL,
            semantic_similarity REAL,
            word_overlap REAL,
            correct_concepts TEXT,
            missing_concepts TEXT,
            improvement_suggestions TEXT,
            created_at TEXT
        )
    """)

    # Check whether user_id already exists.
    cursor.execute("PRAGMA table_info(evaluations)")

    columns = [
        column["name"]
        for column in cursor.fetchall()
    ]

    # Add user_id without deleting existing records.
    if "user_id" not in columns:

        cursor.execute("""
            ALTER TABLE evaluations
            ADD COLUMN user_id INTEGER
            REFERENCES users(id)
        """)

    connection.commit()
    connection.close()


# ==========================================
# 4. SAVE EVALUATION
# ==========================================

def save_evaluation(
    subject,
    topic,
    difficulty,
    question,
    student_answer,
    expected_answer,
    evaluation,
    user_id=None
):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        correct_concepts = evaluation.get(
            "correct_concepts", []
        )

        missing_concepts = evaluation.get(
            "missing_concepts", []
        )

        improvement = evaluation.get(
            "improvement_suggestions", ""
        )

        cursor.execute("""
            INSERT INTO evaluations (
                subject,
                topic,
                difficulty,
                question,
                student_answer,
                expected_answer,
                overall_score,
                semantic_similarity,
                word_overlap,
                correct_concepts,
                missing_concepts,
                improvement_suggestions,
                created_at,
                user_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            subject,
            topic,
            difficulty,
            question,
            student_answer,
            expected_answer,
            evaluation.get("score", 0),
            evaluation.get("semantic_similarity", 0),
            evaluation.get("word_overlap", 0),
            json.dumps(correct_concepts),
            json.dumps(missing_concepts),
            improvement,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            user_id
        ))

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


# ==========================================
# 5. FETCH STUDENT HISTORY
# ==========================================

def get_evaluation_history(limit=100, user_id=None):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        if user_id is None:

            cursor.execute("""
                SELECT *
                FROM evaluations
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))

        else:

            cursor.execute("""
                SELECT *
                FROM evaluations
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
            """, (user_id, limit))

        records = cursor.fetchall()

        return [dict(record) for record in records]

    finally:
        connection.close()


# ==========================================
# 6. PERFORMANCE SUMMARY
# ==========================================

def get_performance_summary(user_id=None):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        if user_id is None:

            cursor.execute("""
                SELECT
                    COUNT(*) AS total_attempts,
                    ROUND(AVG(overall_score), 2) AS average_score,
                    ROUND(MAX(overall_score), 2) AS highest_score,
                    ROUND(MIN(overall_score), 2) AS lowest_score
                FROM evaluations
            """)

        else:

            cursor.execute("""
                SELECT
                    COUNT(*) AS total_attempts,
                    ROUND(AVG(overall_score), 2) AS average_score,
                    ROUND(MAX(overall_score), 2) AS highest_score,
                    ROUND(MIN(overall_score), 2) AS lowest_score
                FROM evaluations
                WHERE user_id = ?
            """, (user_id,))

        result = cursor.fetchone()

        return dict(result)

    finally:
        connection.close()