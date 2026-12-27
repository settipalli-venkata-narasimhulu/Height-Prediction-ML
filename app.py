
# ==========================================
# 1. IMPORT REQUIRED LIBRARIES
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from database import save_prediction, get_predictions

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score


# ==========================================
# 2. LOAD TRAINED MODEL AND SCALER
# ==========================================

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))


# ==========================================
# 3. LOAD DATASET
# ==========================================

df = pd.read_csv(
    r"C:\Users\SIVA\Downloads\height-weight.csv"
)


# ==========================================
# 4. CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #eff6ff, #f5f3ff);
    color: #1e293b;
}

/* Page width */
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

/* Main title and headings */
h1, h2, h3 {
    color: #1e3a8a !important;
    font-weight: 800 !important;
}

h1 {
    text-align: center;
    font-size: 40px !important;
}

/* Input field */
div[data-baseweb="input"] {
    background-color: white !important;
    border: 2px solid #c7d2fe !important;
    border-radius: 10px !important;
}

div[data-baseweb="input"] input {
    color: #1e293b !important;
}

/* Predict button */
.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px 30px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #1d4ed8;
}

/* Performance metric cards */
[data-testid="stMetric"] {
    background-color: white !important;
    border: 2px solid #c7d2fe;
    border-radius: 14px;
    padding: 20px;
}

/* Metric headings */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #1e3a8a !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

/* Metric values */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #111827 !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

/* Prediction history table */
[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 12px;
}

/* Success and information messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. APPLICATION TITLE
# ==========================================

st.title("Height Prediction - ML Demo")

st.write(
    "An educational demonstration of "
    "Linear Regression using Streamlit."
)


# ==========================================
# 6. USER INPUT AND PREDICTION
# ==========================================

st.subheader("Enter Input Details")

weight = st.number_input(
    "Enter weight (kg)",
    min_value=1.0,
    max_value=200.0,
    value=60.0
)

if st.button("Predict"):

    # Scale user input
    scaled_weight = scaler.transform([[weight]])

    # Generate prediction
    prediction = model.predict(scaled_weight)[0]

    # Save prediction in SQLite
    save_prediction(weight, prediction)

    # Display prediction
    st.success(
        f"Demo predicted value: {prediction:.2f}"
    )


# ==========================================
# 7. PREDICTION HISTORY
# ==========================================

st.subheader("Prediction History")

records = get_predictions()

if records:

    # Convert database records into DataFrame
    df_history = pd.DataFrame(
        records,
        columns=[
            "ID",
            "Weight",
            "Predicted Height"
        ]
    )

    # Display history table
    st.dataframe(
        df_history,
        hide_index=True
    )

else:
    st.info("No prediction history available.")


# ==========================================
# 8. WEIGHT VS HEIGHT VISUALIZATION
# ==========================================

st.subheader("Weight vs Height Visualization")

# Sort data for drawing regression line
sorted_data = df.sort_values("Weight")

X_graph = sorted_data[["Weight"]]

# Apply the same scaler
X_graph_scaled = scaler.transform(X_graph)

# Generate regression line predictions
y_graph = model.predict(X_graph_scaled)

# Create graph
fig, ax = plt.subplots(figsize=(9, 5))

# Actual dataset points
ax.scatter(
    df["Weight"],
    df["Height"],
    label="Actual Data"
)

# Regression line
ax.plot(
    sorted_data["Weight"],
    y_graph,
    label="Regression Line"
)

# Graph labels
ax.set_xlabel("Weight")
ax.set_ylabel("Height")
ax.set_title("Weight vs Height")
ax.legend()
ax.grid(alpha=0.3)

# Display graph
st.pyplot(fig)

plt.close(fig)


# ==========================================
# 9. MODEL PERFORMANCE METRICS
# ==========================================

st.subheader("Model Performance Metrics")

# Separate input and output
X = df[["Weight"]]
y = df["Height"]

# Split dataset (same settings as training)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scale testing data
X_test_scaled = scaler.transform(X_test)

# Predict testing data
y_pred = model.predict(X_test_scaled)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


# ==========================================
# 10. DISPLAY PERFORMANCE METRICS
# ==========================================

col1, col2 = st.columns(2)

with col1:
    st.metric("MAE", f"{mae:.2f}")

with col2:
    st.metric("MSE", f"{mse:.2f}")

col3, col4 = st.columns(2)

with col3:
    st.metric("RMSE", f"{rmse:.2f}")

with col4:
    st.metric("R² Score", f"{r2:.3f}")


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Built using Python, Scikit-learn, "
    "Streamlit, Matplotlib and SQLite."
)

st.caption(
    "Educational ML demonstration only; "
    "not a reliable real-world height estimator."
)
