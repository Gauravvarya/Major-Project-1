import pandas as pd

from sklearn.model_selection import train_test_split


# -----------------------------
# 1. Load dataset
# -----------------------------

df = pd.read_csv("student_performance2.csv")


# -----------------------------
# 2. Convert attendance
# -----------------------------

df["Average attendance on class"] = pd.to_numeric(
    df["Average attendance on class"],
    errors="coerce"
)


# -----------------------------
# 3. Define features
# -----------------------------

features = [
    "Age",
    "Current Semester",
    "How many hour do you study daily?",
    "How many times do you seat for study in a day?",
    "What is your preferable learning mode?",
    "Do you use smart phone?",
    "Do you have personal Computer?",
    "How many hour do you spent daily in social media?",
    "Status of your English language proficiency",
    "Average attendance on class",
    "Did you ever fall in probation?",
    "Did you ever got suspension?",
    "Do you attend in teacher consultancy for any kind of academical problems?",
    "How many hour do you spent daily on your skill development?",
    "Are you engaged with any co-curriculum activities?",
    "What was your previous SGPA?",
    "How many Credit did you have completed?"
]


# -----------------------------
# 4. Target
# -----------------------------

target = "What is your current CGPA?"


# -----------------------------
# 5. Create X and y
# -----------------------------

X = df[features]
y = df[target]


# -----------------------------
# 6. Train/Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# -----------------------------
# 7. Display information
# -----------------------------

print("Original dataset:", X.shape)

print("\nTraining data:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting data:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)