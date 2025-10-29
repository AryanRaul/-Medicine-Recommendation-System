# ===============================
# main.py - Flask app with disease_model_full.pkl
# ===============================

from flask import Flask, request, render_template, redirect, url_for, session
import numpy as np
import pandas as pd
import pickle
import re
from rapidfuzz import process, fuzz

# -----------------------
# Flask app
# -----------------------
app = Flask(__name__)
app.secret_key = "supersecretkey"   # required for session

# -----------------------
# Load database / CSVs
# -----------------------
sym_des = pd.read_csv("datasets/symtoms_df.csv")
precautions = pd.read_csv("datasets/precautions_df.csv")
workout = pd.read_csv("datasets/workout_df.csv")
description = pd.read_csv("datasets/description.csv")
medications = pd.read_csv('datasets/medications.csv')
diets = pd.read_csv("datasets/diets.csv")

# -----------------------
# Load trained model, encoder, and feature list
# -----------------------
with open('models/disease_model_full.pkl', 'rb') as f:
    data = pickle.load(f)  # This is a dict

svc = data['model']          # VotingClassifier ensemble
le = data['le']              # Fitted LabelEncoder
all_symptoms = data['all_symptoms']  # List of symptom features


# -----------------------
# NLP / Fuzzy matching
# -----------------------
def clean_symptom(symptom, symptom_list):
    if pd.isna(symptom) or symptom.strip() == '':
        return None
    symptom_clean = re.sub(r'[^a-z\s]', '', symptom.lower().replace("_", " ")).strip()
    normalized_symptoms = [s.replace("_", " ").lower() for s in symptom_list]
    match, score, idx = process.extractOne(symptom_clean, normalized_symptoms, scorer=fuzz.WRatio)
    if score >= 70:
        return symptom_list[idx]
    return None

# -----------------------
# Prediction function
# -----------------------
def get_predicted_value(patient_symptoms):
    input_vector = np.zeros(len(all_symptoms))
    for item in patient_symptoms:
        cleaned_item = clean_symptom(item, all_symptoms)  # fuzzy matching
        if cleaned_item:
            input_vector[all_symptoms.index(cleaned_item)] = 1

    pred_idx = svc.predict([input_vector])[0]
    pred_disease = le.inverse_transform([pred_idx])[0]

    # Get probability of predicted disease
    pred_prob = svc.predict_proba([input_vector])[0][pred_idx]

    return pred_disease, pred_prob


# -----------------------
# Helper function for precautions, meds, diet, workout
# -----------------------
def helper(dis):
    # Normalize the predicted disease
    dis = dis.strip().lower()

    # Normalize all dataset disease names once
    description['Disease'] = description['Disease'].str.strip().str.lower()
    precautions['Disease'] = precautions['Disease'].str.strip().str.lower()
    medications['Disease'] = medications['Disease'].str.strip().str.lower()
    diets['Disease'] = diets['Disease'].str.strip().str.lower()
    workout['disease'] = workout['disease'].str.strip().str.lower()

    # Description
    desc_series = description[description['Disease'] == dis]['Description']
    desc = " ".join([str(w) for w in desc_series]) if not desc_series.empty else "No description available."

    # Precautions
    pre_df = precautions[precautions['Disease'] == dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']]
    pre = pre_df.values.flatten().tolist() if not pre_df.empty else ["No precautions available."]

    # Medications
    med = medications[medications['Disease'] == dis]['Medication'].tolist()
    if not med:
        med = ["No medications available."]

    # Diet
    die = diets[diets['Disease'] == dis]['Diet'].tolist()
    if not die:
        die = ["No diet suggestions available."]

    # Workout
    wrkout = workout[workout['disease'] == dis]['workout'].tolist()
    if not wrkout:
        wrkout = ["No workout suggestions available."]

    return desc, pre, med, die, wrkout


# ========================
# ROUTES
# ========================
@app.route("/")
def index():
    data = session.pop("results", None)
    return render_template("index.html", **(data or {}))

@app.route("/predict", methods=["POST"])
def predict():
    symptoms = request.form.get("symptoms")
    user_symptoms = [s.strip("[]' ") for s in symptoms.split(",") if s.strip()]

    if not user_symptoms or user_symptoms == ["Symptoms"]:
        session["results"] = {"message": "Please enter at least one valid symptom"}
        return redirect(url_for("index"))

    # Clean and validate symptoms (fuzzy matching)
    corrected_symptoms = []
    invalid = []
    for s in user_symptoms:
        cleaned = clean_symptom(s, all_symptoms)
        if cleaned:
            corrected_symptoms.append(cleaned)
        else:
            invalid.append(s)

    if invalid:
        session["results"] = {
            "message": f"The following symptoms are not recognized: {', '.join(invalid)}"
        }
        return redirect(url_for("index"))
    
    predicted_disease, pred_prob = get_predicted_value(user_symptoms)  # now returns probability
    dis_des, precautions_list, medications_list, diet_list, workout_list = helper(predicted_disease)
    
    session["results"] = {
        "predicted_disease": predicted_disease,
        "predicted_probability": f"{pred_prob*100:.2f}%",  
        "dis_des": dis_des,
        "my_precautions": precautions_list,
        "medications": medications_list,
        "my_diet": diet_list,
        "workout": workout_list
    }
    session["entered_symptoms"] = ", ".join(user_symptoms)
    session["corrected_symptoms"] = ", ".join(corrected_symptoms)
    return redirect(url_for("index"))


# routes

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/overview')
def overview():
    return render_template("overview.html")

@app.route('/faq')
def faq():
    return render_template("faq.html")

# ========================
# Run app
# ========================
if __name__ == '__main__':
    app.run(debug=True)
