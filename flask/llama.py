# wellness_report.py

import ollama

# Local Llama model name
MODEL_NAME = "llama3.1:8b"

def generate_wellness_summary(patient_data: dict, prediction: str, probability: float, model_type: str) -> str:
    """
    Generates a human-readable wellness summary using the local Llama model via Ollama.

    Parameters:
        patient_data (dict): Patient input data
        prediction (str): Model's predicted category (e.g., "Low Risk", "Moderate Risk")
        probability (float): Estimated probability of potential risk
        model_type (str): "heart" or "kidney" - selects the appropriate prompt

    Returns:
        str: Human-readable wellness report text
    """

    # HEART MODEL PROMPT
    if model_type.lower() == "heart":
        system_prompt = f"""
You are a friendly wellness assistant writing a brief, personalized heart health report.
The input below is from a sample record. This is NOT a medical report and should NOT give diagnoses.

Patient information: {patient_data}

Note: 
- 'cp' = chest pain type
- 'trestbps' = resting blood pressure (mmHg)
- 'chol' = serum cholesterol (mg/dL)
- 'fbs' = fasting blood sugar > 120 mg/dL (TRUE/FALSE)
- 'restecg' = resting electrocardiographic result
- 'thalch' = maximum heart rate achieved
- 'exang' = exercise induced angina (TRUE/FALSE)
- 'oldpeak' = ST depression induced by exercise relative to rest
- 'slope' = slope of the ST segment
- 'ca' = number of major vessels colored by fluoroscopy
- 'thal' = thalassemia status

Model prediction category: {prediction}
Estimated probability of potential risk: {probability}%

Write a 3–5 sentence wellness summary that:
- References specific values naturally
- Explains which values are normal and which are slightly elevated
- Suggests practical lifestyle tips (balanced diet, exercise, stress management)
- Sounds encouraging and human — avoid clinical or technical jargon
- Ends with:
"This is an AI-generated wellness summary based on statistical likelihood, not a medical diagnosis. Always consult a certified healthcare professional for medical advice."

Format:
---
Personalized Wellness Summary:
<your text here>
---
"""

    # KIDNEY MODEL PROMPT
    elif model_type.lower() == "kidney":
        system_prompt = f"""
You are a friendly wellness assistant writing a brief, personalized kidney health report.
The input below is from a sample record. This is NOT a medical report and should NOT give diagnoses.

Patient information: {patient_data}

Note: 
- 'bp' = blood pressure (mmHg)
- 'sg' = specific gravity
- 'al' = albumin
- 'bgr' = blood glucose random
- 'bu' = blood urea (mg/dL)
- 'sc' = serum creatinine (mg/dL)
- 'hemo' = hemoglobin (g/dL)
- 'pcv' = packed cell volume (%)
- 'htn' = hypertension (0=No, 1=Yes)
- 'dm' = diabetes (0=No, 1=Yes)
- 'cad' = coronary artery disease (0=No, 1=Yes)

Model prediction category: {prediction}
Estimated probability of potential risk: {probability}%

Write a 3–5 sentence report that:
- References key kidney-related values naturally
- Explains which values are within healthy ranges and which may need attention
- Suggests practical lifestyle tips (hydration, diet, exercise, limiting salt, monitoring sugar)
- Sounds encouraging, human, and educational — avoid overly clinical or generic phrasing
- Avoid words like "diagnose", "treatment", or "disease"
- NEED ONLY ABOUT 100 WORDS

Format:
Personalized Wellness Summary:
<your text here>
"""
    else:
        raise ValueError("Invalid model_type. Choose 'heart' or 'kidney'.")

    # Call Ollama locally
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a helpful wellness assistant."},
            {"role": "user", "content": system_prompt}
        ]
    )

    return response["message"]["content"]



