import os
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE, "adaboost.pkl"))

# name: (label, min, max, step)
NUMBERS = {
    "Age": ("Age (years)", 18, 100, 1),
    "RestingBP": ("Resting blood pressure (mm Hg)", 70, 220, 1),
    "Cholesterol": ("Cholesterol (mg/dL)", 80, 610, 1),
    "MaxHR": ("Maximum heart rate (bpm)", 60, 220, 1),
    "Oldpeak": ("Oldpeak (ST depression)", -3, 7, 0.1),
}
# Codes assume LabelEncoder (alphabetical) was used during training
CHOICES = {
    "Gender": ("Gender", [(0, "Female"), (1, "Male")]),
    "ChestPainType": ("Chest pain type", [(0, "Asymptomatic"), (1, "Atypical angina"),
                                          (2, "Non-anginal pain"), (3, "Typical angina")]),
    "FastingBS": ("Fasting blood sugar above 120 mg/dL", [(0, "No"), (1, "Yes")]),
    "RestingECG": ("Resting ECG", [(0, "LV hypertrophy"), (1, "Normal"), (2, "ST-T abnormality")]),
    "ExerciseAngina": ("Chest pain during exercise", [(0, "No"), (1, "Yes")]),
    "ST_Slope": ("ST slope", [(0, "Down"), (1, "Flat"), (2, "Up")]),
}

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart disease risk check</title>
<link href="https://fonts.googleapis.com/css2?family=Lexend:wght@400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;background:#eef3f8;color:#14233b;font:16px/1.5 Lexend,sans-serif}
header{background:#12325c;color:#fff;padding:36px 20px 80px;text-align:center}
header h1{margin:0;font-size:2rem}
header svg{width:min(420px,90%);height:50px;stroke:#ff6b81;stroke-width:2.5;fill:none}
main{max-width:760px;margin:-56px auto 30px;padding:0 16px}
form,.result{background:#fff;border-radius:16px;padding:28px;box-shadow:0 10px 30px #12325c22}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}
label{display:flex;flex-direction:column;justify-content:flex-end;gap:6px;font-size:.9rem}
input,select{font:inherit;padding:10px 12px;border:1px solid #c5d2e3;border-radius:8px;background:#fff;color:inherit;width:100%}
input:focus,select:focus{outline:3px solid #6fa8ff;border-color:transparent}
button{grid-column:1/-1;font:600 1rem Lexend,sans-serif;padding:14px;border:0;border-radius:10px;background:#d7304d;color:#fff;cursor:pointer}
button:hover{background:#b8213c}
.result{margin-bottom:18px;border-left:8px solid #1d8a5b}
.result.high{border-color:#d7304d}
.result h2{margin:0 0 4px}
small{display:block;text-align:center;margin-top:16px;color:#51617a}
</style></head><body>
<header><h1>Heart disease risk check</h1>
<svg viewBox="0 0 400 50"><path d="M0 28H130l10-8 10 8h16l8 14 12-40 12 44 8-18h24l14-10 14 10h142"/></svg>
<div>Enter the patient’s details to get the model’s prediction.</div></header>
<main>
{% if error %}<div class="result high">{{ error }}</div>{% endif %}
{% if pred is not none %}
<div class="result {{ 'high' if pred == 1 else '' }}" role="status">
<h2>{{ 'Higher risk of heart disease' if pred == 1 else 'Lower risk of heart disease' }}</h2>
<div>{{ 'Please consult a cardiologist.' if pred == 1 else 'This does not rule out heart disease.' }}</div></div>
{% endif %}
<form method="post">
{% for n, (label, lo, hi, step) in numbers.items() %}
<label>{{ label }}<input type="number" name="{{ n }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}" value="{{ values.get(n, '') }}" required></label>
{% endfor %}
{% for n, (label, opts) in choices.items() %}
<label>{{ label }}<select name="{{ n }}" required><option value="">Select</option>
{% for code, text in opts %}<option value="{{ code }}" {{ 'selected' if values.get(n) == code|string }}>{{ text }}</option>{% endfor %}
</select></label>
{% endfor %}
<button type="submit">Check risk</button>
</form>
<small>For learning purposes only. This is not a medical diagnosis.</small>
</main></body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    pred = error = None
    if request.method == "POST":
        try:
            row = {col: float(request.form[col]) for col in model.feature_names_in_}
            pred = int(model.predict(pd.DataFrame([row]))[0])
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid value."
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES,
                                  values=request.form, pred=pred, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
