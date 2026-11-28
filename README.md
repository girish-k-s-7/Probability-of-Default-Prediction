# CreditRisk AI – Probability of Default Prediction

A Machine Learning and Generative AI project that predicts the probability of a credit card customer defaulting on their payments and provides a natural-language explanation of the prediction using Google's Gemini AI.

## Project Overview

The **Probability of Default (PD) Prediction** project aims to estimate the likelihood that a credit card customer may fail to meet their repayment obligations.

The application uses a trained Machine Learning model to calculate the probability of default. It then compares the predicted probability against a classification threshold to classify the customer as either **Default** or **No default**.

To make the results easier to understand, the project integrates Google's Gemini AI to generate explanations in simple, human-readable language.

## Key Features

- Predicts the probability of customer credit default.
- Uses a trained Random Forest model for prediction.
- Supports classification using a configurable decision threshold.
- Validates customer input through Pydantic.
- Provides REST API endpoints using FastAPI.
- Integrates Google Gemini AI for natural-language prediction explanations.
- Includes a fallback explanation when Gemini is unavailable.
- Provides a web interface for entering customer information and viewing results.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas |
| Class Imbalance Handling | SMOTE, Class Weighting |
| Backend | FastAPI |
| Data Validation | Pydantic |
| AI Integration | Google Gemini API |
| Frontend | HTML, CSS, JavaScript |
| Model Serialization | Joblib |
| Environment Management | Python-dotenv |
| API Server | Uvicorn |

## Dataset

**Dataset:** UCI Credit Card Default Dataset

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

Dataset details:

- Total records: 30,000
- Input features: 23
- Target variable: `DEFAULT`

The target variable represents the customer's default status:

- `0` – No default
- `1` – Default

### Feature Description

The 23 input features are grouped into four categories:

| Category | Features | Description |
|---|---|---|
| Personal Information | X1–X5 | Credit limit, sex category, education, marital status and age |
| Repayment History | X6–X11 | Monthly repayment status |
| Monthly Bill Amounts | X12–X17 | Credit card bill amounts recorded for each month |
| Previous Payment Amounts | X18–X23 | Actual amounts paid by the customer for each month |

These features help the model identify patterns in historical customer credit and repayment behaviour.

## Machine Learning Approach

Several Machine Learning experiments were explored during development.

### Models and Techniques

1. Logistic Regression – Baseline model.
2. Class-Balanced Logistic Regression – Explored to address class imbalance.
3. SMOTE with Logistic Regression – Used to experiment with minority-class oversampling.
4. Random Forest – Used for default prediction.
5. Improved Random Forest – Saved as the `best_model.pkl` artifact.

The backend loads `best_model.pkl` when available and otherwise falls back to `random_forest.pkl`.

### Probability and Classification

The model uses `predict_proba()` to estimate the probability of default.

A classification threshold converts this probability into a final prediction.

For example:

- Predicted default probability: 48.33%
- Classification threshold: 50%
- Final classification: No default

If the predicted probability is equal to or greater than the threshold, the customer is classified as **Default**. Otherwise, the classification is **No default**.

The threshold is configurable through the corresponding threshold text file.

## Gemini AI Integration

Google Gemini AI is integrated to explain the Machine Learning prediction in simple English.

The application passes the prediction information to Gemini, including:

- Model name
- Estimated default probability
- Classification result
- Decision threshold

Gemini generates a natural-language explanation to help users understand the prediction.

**Important:** The Machine Learning model calculates the probability and classification. Gemini is responsible only for generating the explanation.

A fallback explanation is also implemented so that the application can provide an explanation when Gemini is unavailable.

## Application Architecture

```text
                 USER
                   |
                   v
          HTML / CSS / JavaScript
                   |
                   v
             FastAPI Backend
                   |
          Customer Input Validation
                   |
                   v
           Random Forest Model
                   |
                   v
         Default Probability
                   |
                   v
          Classification Logic
                   |
                   v
             Gemini AI
                   |
                   v
        Natural Language Explanation
                   |
                   v
           Prediction Response
                   |
                   v
              FRONTEND
```

## Project Structure

```text
pd_with_genai/
│
├── artifacts/
│   ├── best_model.pkl
│   ├── random_forest.pkl
│   ├── best_model_threshold.txt
│   └── random_forest_threshold.txt
│
├── data/
│   └── raw/
│       └── credit_default.csv
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── .venv/
│
├── .env
├── main.py
├── prepare_data2.py
└── README.md
```

*Note: The structure above highlights the main files and artifacts discussed during development. Other training scripts and generated files may also exist in the repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate into the project directory:

```bash
cd pd_with_genai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the required packages:

```bash
pip install fastapi uvicorn pandas scikit-learn joblib python-dotenv google-genai imbalanced-learn ucimlrepo
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace `your_gemini_api_key` with your actual Gemini API key.

Never upload your API key or other secrets to GitHub.

### 5. Run the Backend

Open a terminal and execute:

```bash
cd pd_with_genai
source .venv/bin/activate
uvicorn main:app --reload
```

The backend will run at:

`http://127.0.0.1:8000`

FastAPI interactive API documentation:

`http://127.0.0.1:8000/docs`

### 6. Run the Frontend

Open a second terminal:

```bash
cd pd_with_genai
python -m http.server 5501 --bind 127.0.0.1 --directory frontend
```

Open the application in your browser:

`http://127.0.0.1:5501/index.html`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns application information |
| GET | `/health` | Checks backend health |
| GET | `/model-info` | Returns model information, feature count and threshold |
| POST | `/predict` | Accepts customer information and returns prediction results |

### Prediction Response

The `/predict` endpoint returns information such as:

- Model name
- Default probability
- Classification threshold
- Prediction result
- Natural-language explanation
- Explanation source (Gemini or Fallback)

## Limitations

- Predictions are estimates based on patterns learned from historical data.
- A predicted probability does not guarantee that a customer will or will not default.
- The classification threshold affects the final prediction.
- Model performance must be evaluated carefully before any real-world lending application.
- The Gemini-generated explanation is intended to improve readability and does not independently verify the model's prediction.
- This project is an educational demonstration and should not be used as the sole basis for real financial decisions.

## Future Improvements

- Perform more comprehensive model evaluation and comparison.
- Optimize the classification threshold using validation data.
- Improve model explainability using feature-level explanations.
- Add automated testing for API endpoints.
- Improve frontend presentation and prediction visualization.
- Evaluate model fairness and reliability before real-world use.

## Disclaimer

This project is developed for educational and demonstration purposes. It does not provide financial advice or make actual lending decisions.

---

**Developed as a Machine Learning + Generative AI project using Python, FastAPI and Google Gemini AI.**
