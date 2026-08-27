from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Hello Prachiti! FastAPI is running successfully."}

import pickle
from pydantic import BaseModel

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Define input structure
class InputData(BaseModel):
    feature1: float
    feature2: float
    feature3: float

@app.post("/predict")
def predict(data: InputData):
    prediction = model.predict([[data.feature1, data.feature2, data.feature3]])
    return {"prediction": int(prediction[0])}

from fastapi import FastAPI
from pydantic import BaseModel
import pickle

# Load the model
model = pickle.load(open("model.pkl", "rb"))

app = FastAPI()

# Define the input structure
class InputData(BaseModel):
    feature1: float
    feature2: float
    feature3: float

@app.post("/predict")
def predict(data: InputData):
    # Convert input into a list for prediction
    prediction = model.predict([[data.feature1, data.feature2, data.feature3]])
    return {"prediction": int(prediction[0])}
