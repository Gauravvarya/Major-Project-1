import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import seaborn as sns
import matplotlib.pyplot as plt
import pickle

# 1️⃣ Load dataset
df = pd.read_csv("student_performance2.csv")

# 2️⃣ Clean column names for consistency
df.columns = [col.strip().replace(" ", "_").replace(".", "").replace("?", "").replace("/", "_") for col in df.columns]

# 3️⃣ Handle missing values safely
if "What_are_the_skills_do_you_have_" in df.columns:
    df["What_are_the_skills_do_you_have_"].fillna("Unknown", inplace=True)

# 4️⃣ Encode categorical columns
categorical_cols = df.select_dtypes(include="object").columns
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# 5️⃣ Scale numeric columns
scaler = StandardScaler()
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# 6️⃣ Optional visualization
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

print("Columns in dataset:", df.columns.tolist())

# 7️⃣ Train model
target = "What_is_your_current_CGPA"
X = df.drop(columns=[target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)

print("Accuracy:", rf_model.score(X_test, y_test))

# 8️⃣ Save model + preprocessing objects
pickle.dump(rf_model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(encoders, open("label_encoders.pkl", "wb"))

print("💾 Saved: model.pkl, scaler.pkl, label_encoders.pkl")
