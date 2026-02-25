from flask import Flask, request, render_template, jsonify
from pymongo import MongoClient
import joblib
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# MongoDB Connection
client = MongoClient("")
db = client["employee_db123"]
prediction_collection = db["predictions123"]

# Load Model
model = joblib.load("promotion_model.pkl")

@app.route("/")
def home():
    return render_template("form.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = {
        "department": request.form["department"],
        "education": request.form["education"],
        "gender": request.form["gender"],
        "recruitment_channel": request.form["recruitment_channel"],
        "previous_year_rating": int(request.form["previous_year_rating"])
    }

    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]

    result = "Promoted" if prediction == 1 else "Not Promoted"

    # Store prediction in MongoDB
    data["prediction"] = result
    data["timestamp"] = datetime.now()
    prediction_collection.insert_one(data)

    return render_template("form.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
