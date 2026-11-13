
import os
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel, Field


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# 2. LOAD TRAINED MACHINE LEARNING MODEL
# --------------------------------------------------

best_model_path = ARTIFACT_DIR / "best_model.pkl"
random_forest_path = ARTIFACT_DIR / "random_forest.pkl"

if best_model_path.exists():
    MODEL_PATH = best_model_path
elif random_forest_path.exists():
    MODEL_PATH = random_forest_path
else:
    raise FileNotFoundError(
        "No trained model found. Please check the artifacts folder."
    )

model = joblib.load(MODEL_PATH)

print(f"Loaded machine learning model: {MODEL_PATH.name}")


# --------------------------------------------------
# 3. LOAD CLASSIFICATION THRESHOLD
# --------------------------------------------------

threshold_path = (
    ARTIFACT_DIR / "best_model_threshold.txt"
    if MODEL_PATH.name == "best_model.pkl"
    else ARTIFACT_DIR / "random_forest_threshold.txt"
)

if threshold_path.exists():
    threshold = float(threshold_path.read_text().strip())
else:
    threshold = 0.5

print(f"Classification threshold: {threshold:.0%}")


# --------------------------------------------------
# 4. INITIALIZE GEMINI
# --------------------------------------------------

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key) if api_key else None

if client:
    print("Gemini client initialized.")
else:
    print("Gemini API key not found. Using fallback explanations.")


# --------------------------------------------------
# 5. CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Probability of Default API",
    description=(
        "Predicts credit default probability using machine learning "
        "and generates explanations using Gemini."
    ),
    version="1.0.0",
)


# --------------------------------------------------
# 6. CONFIGURE CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 7. CUSTOMER INPUT VALIDATION
# --------------------------------------------------

class CustomerData(BaseModel):

    # Personal and demographic information
    X1: float = Field(ge=0)
    X2: int = Field(ge=1, le=2)
    X3: int = Field(ge=0, le=6)
    X4: int = Field(ge=0, le=3)
    X5: int = Field(ge=18, le=100)

    # Repayment status
    X6: int = Field(ge=-2, le=8)
    X7: int = Field(ge=-2, le=8)
    X8: int = Field(ge=-2, le=8)
    X9: int = Field(ge=-2, le=8)
    X10: int = Field(ge=-2, le=8)
    X11: int = Field(ge=-2, le=8)

    # Bill statement amounts
    X12: float
    X13: float
    X14: float
    X15: float
    X16: float
    X17: float

    # Previous payment amounts
    X18: float
    X19: float
    X20: float
    X21: float
    X22: float
    X23: float


# --------------------------------------------------
# 8. GEMINI AI EXPLANATION
# --------------------------------------------------

def explain_prediction(
    probability: float,
    prediction: int,
    model_name: str,
    threshold: float,
) -> tuple[str, str]:

    classification = (
        "Default" if prediction == 1 else "No default"
    )

    # Fallback explanation if Gemini is unavailable
    fallback = f"""
The {model_name} machine learning model has analysed the customer's credit and repayment information to estimate their risk of defaulting on credit payments.

Based on the information provided, the model estimates the probability of default at {probability:.2%}. Using a decision threshold of {threshold:.0%}, the model classifies this customer as "{classification}".

In simple terms, the estimated probability is currently {"below" if probability < threshold else "equal to or above"} the selected threshold. Therefore, the model's prediction is "{classification}".

It is important to understand that this result is an estimate based on patterns identified in historical credit data. It does not guarantee the customer's future repayment behaviour. The prediction should be considered as supporting information during credit risk assessment and should not be used as the sole basis for making lending decisions.
"""

    if client is None:
        return fallback.strip(), "Fallback"

    # Gemini prompt
    prompt = f"""
You are an experienced credit risk analyst.

Explain the following machine learning prediction
in a professional, detailed, and beginner-friendly way.

PREDICTION DETAILS:
- Model: {model_name}
- Default Probability: {probability:.2%}
- Classification Threshold: {threshold:.0%}
- Classification: {classification}

Generate the explanation using the following format:

1. MODEL INFORMATION

Identify the model and explain how this type of
machine learning algorithm works.

2. PREDICTION SUMMARY

Explain the estimated default probability in simple
language and what the percentage represents.

3. CLASSIFICATION ANALYSIS

Explain why the customer was classified as
'{classification}' using the {threshold:.0%} threshold.

4. HOW THE MODEL WORKS

Explain how machine learning uses historical customer
information, repayment patterns, bill amounts, and
payment amounts to estimate default probability.

5. BUSINESS INTERPRETATION

Explain what this prediction could mean from a
credit risk analysis perspective.

6. IMPORTANT LIMITATIONS

Explain that predictions are estimates and depend on
training data, model quality, and classification threshold.

RULES:

- Use clear section headings.
- Write separate paragraphs under each heading.
- Use bullet points wherever useful.
- Maintain a professional credit-risk analysis tone.
- Explain technical concepts in beginner-friendly language.
- Never invent customer characteristics or feature importance.
- Do not claim a particular feature caused the prediction.
- Do not invent model accuracy or evaluation metrics.
- Do not change the supplied probability or classification.
- Do not present the prediction as a financial decision.
- Clearly mention that this is an educational project.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )

        if response.text and response.text.strip():
            return response.text.strip(), "Gemini"

        print("Gemini returned an empty explanation.")

    except Exception as error:
        print(
            f"Gemini error: {type(error).__name__}: {error}"
        )

    return fallback.strip(), "Fallback"


# --------------------------------------------------
# 9. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Probability of Default API is running",
        "model": MODEL_PATH.name,
    }


# --------------------------------------------------
# 10. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# 11. MODEL INFORMATION ENDPOINT
# --------------------------------------------------

@app.get("/model-info")
def model_info():
    return {
        "model_name": MODEL_PATH.stem,
        "features_required": len(model.feature_names_in_),
        "classification_threshold": threshold,
    }


# --------------------------------------------------
# 12. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict(customer: CustomerData):

    # Convert validated customer input into a DataFrame
    customer_df = pd.DataFrame(
        [customer.model_dump()]
    )

    # Maintain the original training feature order
    customer_df = customer_df[
        list(model.feature_names_in_)
    ]

    # Calculate default probability
    probability = float(
        model.predict_proba(customer_df)[0, 1]
    )

    # Apply classification threshold
    prediction = int(probability >= threshold)

    # Generate AI explanation
    summary, source = explain_prediction(
        probability=probability,
        prediction=prediction,
        model_name=MODEL_PATH.stem,
        threshold=threshold,
    )

    # Return prediction results to frontend
    return {
        "model_name": MODEL_PATH.stem,
        "default_probability": round(probability, 4),
        "classification_threshold": threshold,
        "prediction": (
            "Default" if prediction == 1 else "No default"
        ),
        "summary": summary,
        "explanation_source": source,
    }
