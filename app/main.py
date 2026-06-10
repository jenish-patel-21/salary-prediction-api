from fastapi import FastAPI
from .schema import salary_input,salary_response

import pandas as pd
import joblib

app = FastAPI(
    title="salary prediction API",
    version="1.0.0"
)

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {
        "message":"Salary Prediction API"
    }

@app.post("/predict",response_model=salary_response)
def predict(data:salary_input):
    input_df = pd.DataFrame([{
        "Age":data.age,
        "Gender":data.Gender,
        "Education Level":data.Education_Level,
        "Job Title":data.job_title,
        "Years of Experience":data.years_of_ex


    }])
    prediction = model.predict(input_df)

    return salary_response(predicted_salary=round(float(prediction[0]),2))
