# train_and_save_model.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
import pickle

# 1️⃣ Load sample data (replace with your dataset)
X, y = load_iris(return_X_y=True)

# 2️⃣ Train a simple model
model = RandomForestClassifier()
model.fit(X, y)

# 3️⃣ Save the trained model as model.pkl
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("✅ model.pkl created successfully!")

model = pickle.load(open("model.pkl", "rb"))
