import os
import re
import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ----------------------------------
# 1. PROJECT PATHS
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "training_data",
    "vivaai_combined_dataset.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "answer_scoring_model.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# ----------------------------------
# 2. LOAD DATASET
# ----------------------------------

print("\nLoading training dataset...")

df = pd.read_csv(DATASET_PATH)

# Remove accidental repeated header rows
df = df[
    df["question"].astype(str).str.lower() != "question"
].copy()

required_columns = [
    "expected_answer",
    "student_answer",
    "overall_score"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df = df.dropna(subset=required_columns)

df["overall_score"] = pd.to_numeric(
    df["overall_score"],
    errors="coerce"
)

df = df.dropna(subset=["overall_score"])

df["expected_answer"] = df["expected_answer"].astype(str)
df["student_answer"] = df["student_answer"].astype(str)

if len(df) < 5:
    raise ValueError("At least 5 valid training examples are required.")

print("Dataset loaded successfully!")
print("Training examples:", len(df))


# ----------------------------------
# 3. LOAD SENTENCE TRANSFORMER
# ----------------------------------

print("\nLoading Sentence-BERT model...")

embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(embedding_model_name)

print("Sentence-BERT loaded successfully!")


# ----------------------------------
# 4. FEATURE EXTRACTION
# ----------------------------------

def get_word_overlap(expected, student):

    expected_words = set(re.findall(r"\b\w+\b", expected.lower()))
    student_words = set(re.findall(r"\b\w+\b", student.lower()))

    if len(expected_words) == 0:
        return 0

    common_words = expected_words.intersection(student_words)

    return len(common_words) / len(expected_words)


def extract_features(expected_answers, student_answers):

    expected_embeddings = embedding_model.encode(
        expected_answers,
        convert_to_numpy=True
    )

    student_embeddings = embedding_model.encode(
        student_answers,
        convert_to_numpy=True
    )

    features = []

    for i in range(len(expected_answers)):

        semantic_similarity = cosine_similarity(
            [expected_embeddings[i]],
            [student_embeddings[i]]
        )[0][0]

        word_overlap = get_word_overlap(
            expected_answers[i],
            student_answers[i]
        )

        expected_length = max(len(expected_answers[i].split()), 1)

        student_length = len(student_answers[i].split())

        length_ratio = min(student_length / expected_length, 2)

        features.append([
            semantic_similarity,
            word_overlap,
            length_ratio
        ])

    return np.array(features)


print("\nExtracting answer features...")

X = extract_features(
    df["expected_answer"].tolist(),
    df["student_answer"].tolist()
)

y = df["overall_score"].to_numpy(dtype=float)

print("Feature extraction completed!")


# ----------------------------------
# 5. CREATE REGRESSION MODEL
# ----------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", Ridge(alpha=1.0))
])


# ----------------------------------
# 6. MODEL VALIDATION
# ----------------------------------

print("\nEvaluating model...")

if len(df) >= 5:

    loo = LeaveOneOut()

    predictions = cross_val_predict(
        model,
        X,
        y,
        cv=loo
    )

    mae = mean_absolute_error(y, predictions)

    rmse = np.sqrt(mean_squared_error(y, predictions))

    print("\nValidation Results")
    print("----------------------")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    if len(df) >= 10:
        print("R2 Score:", round(r2_score(y, predictions), 2))

    print("\nNote: Results are exploratory because the dataset is small.")


# ----------------------------------
# 7. TRAIN FINAL MODEL
# ----------------------------------

print("\nTraining final model...")

model.fit(X, y)

print("Training completed!")


# ----------------------------------
# 8. SAVE TRAINED MODEL
# ----------------------------------

saved_data = {
    "model": model,
    "embedding_model": embedding_model_name,
    "feature_names": [
        "semantic_similarity",
        "word_overlap",
        "length_ratio"
    ]
}

joblib.dump(saved_data, MODEL_PATH)

print("\nModel saved successfully!")
print("Saved location:", MODEL_PATH)

print("\nVivaAI answer-scoring model training finished!")