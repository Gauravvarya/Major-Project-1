import pandas as pd

# 1. Load dataset
df = pd.read_csv("student_performance2.csv")

# 2. Convert attendance to numeric
df["Average attendance on class"] = pd.to_numeric(
    df["Average attendance on class"],
    errors="coerce"
)

# 3. Define features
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

# 4. Define target
target = "What is your current CGPA?"

# 5. Create X and y
X = df[features]
y = df[target]

# 6. Display results
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print(y.name)

print("\nMissing values in X:")
print(X.isnull().sum())

print("\nTarget statistics:")
print(y.describe())