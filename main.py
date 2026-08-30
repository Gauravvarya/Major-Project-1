from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

# Load trained model + preprocessing objects
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoders = pickle.load(open("label_encoders.pkl", "rb"))

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Hello Prachiti! FastAPI is running successfully."}

# Define input schema (all dataset features except target CGPA)
class InputData(BaseModel):
    University_Admission_year: int
    Gender: str
    Age: int
    H_S_C_passing_year: int
    Program: str
    Current_Semester: int
    Do_you_have_meritorious_scholarship_: str
    Do_you_use_University_transportation_: str
    How_many_hour_do_you_study_daily_: float
    How_many_times_do_you_seat_for_study_in_a_day_: int
    What_is_your_preferable_learning_mode_: str
    Do_you_use_smart_phone_: str
    Do_you_have_personal_Computer_: str
    How_many_hour_do_you_spent_daily_in_social_media_: float
    Status_of_your_English_language_proficiency: str
    Average_attendance_on_class: float
    Did_you_ever_fall_in_probation_: str
    Did_you_ever_got_suspension_: str
    Do_you_attend_in_teacher_consultancy_for_any_kind_of_academical_problems_: str
    What_are_the_skills_do_you_have_: str
    How_many_hour_do_you_spent_daily_on_your_skill_development_: float
    What_is_you_interested_area_: str
    What_is_your_relationship_status_: str
    Are_you_engaged_with_any_co_curriculum_activities_: str
    With_whom_you_are_living_with_: str
    Do_you_have_any_health_issues_: str
    What_was_your_previous_SGPA_: float
    Do_you_have_any_physical_disabilities_: str
    How_many_Credit_did_you_have_completed_: int
    What_is_your_monthly_family_income_: float


@app.post("/predict")
def predict(data: InputData):
    try:
        # Convert input to DataFrame
        input_df = pd.DataFrame([data.dict()])

        # 🔧 Rename columns to match training names (remove trailing underscores)
        rename_map = {col: col.rstrip("_") for col in input_df.columns if col.rstrip("_") in scaler.feature_names_in_}
        input_df.rename(columns=rename_map, inplace=True)

        # Encode categorical columns
        for col in input_df.select_dtypes(include="object").columns:
            if col in encoders:
                input_df[col] = encoders[col].transform(input_df[col])
            else:
                input_df[col] = 0  # fallback for unseen categories

        # Scale entire feature set
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)

        return {"predicted_value": round(float(prediction[0]), 2)}

    except Exception as e:
        return {"error": str(e)}
