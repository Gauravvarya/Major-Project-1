import pandas as pd

df = pd.read_csv("student_performance2.csv")

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print(df["What is your current CGPA?"].describe())

print(df["What is your current CGPA?"].value_counts().sort_index())

print("\nAttendance values:")
print(df["Average attendance on class"].value_counts())

print("\nPrevious SGPA:")
print(df["What was your previous SGPA?"].describe())

print("\nPrevious SGPA distribution:")
print(df["What was your previous SGPA?"].value_counts().sort_index())

print("\nPrograms:")
print(df["Program"].value_counts())

print("\nLearning modes:")
print(df["What is your preferable learning mode?"].value_counts())

df["Average attendance on class"] = pd.to_numeric(
    df["Average attendance on class"],
    errors="coerce"
)
print("\n unique value in each coloumn:")
print(df.nunique().sort_values())

print("\n categorical columns:")
for col in df.select_dtypes(include="object").columns:
    print(f"{col}: {df[col].nunique()} unique values")

print("\n values of selected categorical columns:")
categorical_columns = ["Gender", "Current Semester", 
                       "What is your preferable learning mode?",
                       "Do you use smart phone?", "Do you have personal Computer?",
                       "Status of your English language proficiency",
                       "Did you ever fall in probation?", "Did you ever got suspension?",
                       "Do you attend in teacher consultancy for any kind of academical problems?",
                       "Are you engaged with any co-curriculum activities?",
                       "Status of your English language proficiency", "Average attendance on class"]
for col in categorical_columns:
    print(f"\n{col}:")
    print(df[col].unique())

