
const form = document.getElementById("prediction-form");
const button = document.getElementById("predict-button");

const resultSection = document.getElementById("result-section");
const errorMessage = document.getElementById("error-message");

// FastAPI prediction endpoint
const API_URL = "http://127.0.0.1:8000/predict";


// ========================================
// CREATE FORM FIELDS
// ========================================

function addField(containerId, name, label, options = null) {

    const container = document.getElementById(containerId);

    const group = document.createElement("div");
    group.className = "form-group";

    const labelElement = document.createElement("label");
    labelElement.htmlFor = name;
    labelElement.textContent = `${label} (${name})`;

    let input;

    if (options) {

        input = document.createElement("select");

        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "Select an option";

        input.appendChild(placeholder);

        options.forEach(([value, text]) => {

            const option = document.createElement("option");

            option.value = value;
            option.textContent = text;

            input.appendChild(option);

        });

    } else {

        input = document.createElement("input");

        input.type = "number";
        input.step = "any";

    }

    input.id = name;
    input.name = name;
    input.required = true;

    group.append(labelElement, input);

    container.appendChild(group);
}


// ========================================
// PERSONAL INFORMATION: X1-X5
// ========================================

addField(
    "personal-fields",
    "X1",
    "Credit limit"
);

addField(
    "personal-fields",
    "X2",
    "Sex category",
    [
        ["1", "Category 1"],
        ["2", "Category 2"]
    ]
);

addField(
    "personal-fields",
    "X3",
    "Education",
    [
        ["0", "Other"],
        ["1", "Graduate school"],
        ["2", "University"],
        ["3", "High school"],
        ["4", "Other category 4"],
        ["5", "Other category 5"],
        ["6", "Other category 6"]
    ]
);

addField(
    "personal-fields",
    "X4",
    "Marital status",
    [
        ["0", "Other"],
        ["1", "Married"],
        ["2", "Single"],
        ["3", "Other category"]
    ]
);


// Age field: X5

const ageField = document.createElement("div");

ageField.className = "form-group";

ageField.innerHTML = `
    <label for="X5">Age (X5)</label>

    <input
        id="X5"
        name="X5"
        type="number"
        min="18"
        max="100"
        step="1"
        required
    >
`;

document
    .getElementById("personal-fields")
    .appendChild(ageField);


// ========================================
// REPAYMENT STATUS: X6-X11
// ========================================

for (let i = 6; i <= 11; i++) {

    addField(
        "repayment-fields",
        `X${i}`,
        `Repayment status — month ${i - 5}`
    );

    const input = document.getElementById(`X${i}`);

    input.step = "1";
    input.min = "-2";
    input.max = "8";

}


// ========================================
// MONTHLY BILLS: X12-X17
// ========================================

for (let i = 12; i <= 17; i++) {

    addField(
        "bill-fields",
        `X${i}`,
        `Monthly bill ${i - 11}`
    );

}


// ========================================
// PREVIOUS PAYMENTS: X18-X23
// ========================================

for (let i = 18; i <= 23; i++) {

    addField(
        "payment-fields",
        `X${i}`,
        `Previous payment ${i - 17}`
    );

}


// ========================================
// DISPLAY ERROR MESSAGE
// ========================================

function showError(message) {

    errorMessage.textContent = message;

    errorMessage.hidden = false;

}


// ========================================
// DISPLAY PREDICTION RESULT
// ========================================

function showResult(result) {

    // Default probability
    document.getElementById("probability-result").textContent =
        `${(result.default_probability * 100).toFixed(2)}%`;


    // Prediction classification
    document.getElementById("prediction-result").textContent =
        result.prediction;


    // Classification threshold
    document.getElementById("threshold-result").textContent =
        result.classification_threshold == null
            ? "Not provided"
            : `${(result.classification_threshold * 100).toFixed(0)}%`;


    // AI explanation
    const summaryElement = document.getElementById("summary-result");

    summaryElement.textContent =
        result.summary || "No explanation was returned by the backend.";


    // Explanation source
    document.getElementById("explanation-source").textContent =
        result.explanation_source || "Not specified";


    // Display results
    resultSection.hidden = false;

    resultSection.scrollIntoView({
        behavior: "smooth"
    });

}


// ========================================
// SUBMIT PREDICTION FORM
// ========================================

form.addEventListener("submit", async (event) => {

    event.preventDefault();

    errorMessage.hidden = true;
    resultSection.hidden = true;

    button.disabled = true;
    button.textContent = "Analyzing...";


    try {

        // Collect form values
        const formData = new FormData(form);

        const customerData = {};

        for (const [key, value] of formData.entries()) {

            customerData[key] = Number(value);

        }


        // Send prediction request to FastAPI
        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(customerData)

        });


        // Read API response
        const result = await response.json();


        // Handle API errors
        if (!response.ok) {

            const details = result.detail;

            const message = Array.isArray(details)

                ? details.map(item =>
                    `${item.loc?.join(".") || "Input"}: ${item.msg}`
                ).join("; ")

                : details || "Prediction request failed.";

            throw new Error(message);

        }


        // Display successful prediction
        showResult(result);


    } catch (error) {

        showError(
            error instanceof TypeError
                ? "Cannot connect to the API. Check that FastAPI is running."
                : error.message
        );

    } finally {

        button.disabled = false;
        button.textContent = "Predict Default Risk";

    }

});


// ========================================
// CLEAR FORM
// ========================================

form.addEventListener("reset", () => {

    resultSection.hidden = true;
    errorMessage.hidden = true;

});
