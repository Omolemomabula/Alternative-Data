

import streamlit as st

st.set_page_config(
    page_title="Outlier Intelligence",
    page_icon="🔍",
    layout="wide"
)

st.title("Outlier Intelligence")

st.subheader(
    "Credit Card Fraud Detection Using Machine Learning"
)

st.write(
    "An interactive dashboard for analysing credit card "
    "transactions and evaluating machine learning models."
)


import pandas as pd
from pathlib import Path

# Locate the project folder
project_dir = Path(__file__).resolve().parent

# Locate the saved evaluation results
results_path = project_dir / "results" / "model_evaluation_results.csv"

# Load the evaluation results
results_df = pd.read_csv(results_path)

# Display the results
st.header("Model Evaluation Results")

st.dataframe(results_df, use_container_width=True)


# Interactive model performance comparison
st.header("Model Performance Comparison")

# Select the metric to compare
metric = st.selectbox(
    "Select a performance metric:",
    ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
)

# Prepare the data for the chart
chart_data = results_df.set_index("Model")[[metric]]

# Display the comparison chart
st.bar_chart(chart_data)

# Explain the selected metric
st.write(
    f"The chart compares the {metric} scores of all five "
    "machine learning model configurations."
)


# Display confusion matrices
st.header("Confusion Matrix Analysis")

# Load saved confusion matrix results
confusion_path = project_dir / "results" / "confusion_matrices.csv"
confusion_df = pd.read_csv(confusion_path)

# Allow the user to select a model
selected_model = st.selectbox(
    "Select a model to view its confusion matrix:",
    confusion_df["Model"].tolist()
)

# Retrieve the selected model's results
selected_row = confusion_df[
    confusion_df["Model"] == selected_model
].iloc[0]

# Arrange the confusion matrix values
matrix = [
    [int(selected_row["TN"]), int(selected_row["FP"])],
    [int(selected_row["FN"]), int(selected_row["TP"])]
]

# Display the confusion matrix
st.write(f"Confusion Matrix for {selected_model}")

st.dataframe(
    pd.DataFrame(
        matrix,
        index=["Actual Legitimate", "Actual Fraud"],
        columns=["Predicted Legitimate", "Predicted Fraud"]
    )
)


# Visualise the selected confusion matrix
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

st.subheader("Confusion Matrix Heatmap")

# Convert the confusion matrix into a NumPy array
matrix_array = np.array(matrix)

# Create the heatmap
fig, ax = plt.subplots(figsize=(7, 5))

heatmap = ax.imshow(
    matrix_array,
    cmap="Blues",
    norm=LogNorm(vmin=1, vmax=max(2, matrix_array.max()))
)

# Add labels
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Legitimate", "Fraud"])
ax.set_yticklabels(["Legitimate", "Fraud"])

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
ax.set_title(f"Confusion Matrix - {selected_model}")

# Display the actual values inside each cell
for i in range(2):
    for j in range(2):
        value = matrix_array[i, j]

        ax.text(
            j, i,
            f"{value:,}",
            ha="center",
            va="center",
            color="white" if value > 1000 else "black",
            fontsize=12,
            fontweight="bold"
        )

# Add a colour scale
fig.colorbar(heatmap, ax=ax, label="Transaction Count")

fig.tight_layout()

# Display the heatmap in Streamlit
st.pyplot(fig, width="stretch")
plt.close(fig)


# ROC and Precision-Recall curve visualisation
st.header("ROC and Precision-Recall Curves")

# Load the saved curve data
curves_path = project_dir / "results" / "model_curves.csv"
curves_df = pd.read_csv(curves_path)

# Allow the user to select the curve type
selected_curve = st.selectbox(
    "Select a curve type:",
    ["ROC", "PR"]
)

# Allow the user to select models
selected_models = st.multiselect(
    "Select models to compare:",
    curves_df["Model"].unique().tolist(),
    default=curves_df["Model"].unique().tolist()
)

# Filter the data
filtered_curves = curves_df[
    (curves_df["Curve"] == selected_curve) &
    (curves_df["Model"].isin(selected_models))
]

# Create the plot
fig, ax = plt.subplots(figsize=(9, 6))

for model_name in selected_models:
    model_data = filtered_curves[
        filtered_curves["Model"] == model_name
    ]

    ax.plot(
        model_data["X"],
        model_data["Y"],
        label=model_name
    )

if selected_curve == "ROC":
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves")
    ax.plot([0, 1], [0, 1], "k--", label="Random Classifier")
else:
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")

ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()

# Display the chart
st.pyplot(fig)
plt.close(fig)


# Random Forest Feature Importance
st.header("Random Forest Feature Importance")

# Load the saved feature importance values
feature_path = project_dir / "results" / "rf_feature_importance.csv"
feature_df = pd.read_csv(feature_path)

# Select a Random Forest configuration
selected_rf = st.selectbox(
    "Select a Random Forest model:",
    ["RF_Original", "RF_SMOTE"]
)

# Select how many features to display
top_n = st.slider(
    "Number of important features to display:",
    min_value=5,
    max_value=30,
    value=10
)

# Filter and sort the feature importance values
selected_features = feature_df[
    feature_df["Model"] == selected_rf
].sort_values("Importance", ascending=False).head(top_n)

# Create a horizontal bar chart
fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(
    selected_features["Feature"][::-1],
    selected_features["Importance"][::-1]
)

ax.set_xlabel("Feature Importance Score")
ax.set_ylabel("Feature")
ax.set_title(f"Top {top_n} Features - {selected_rf}")

fig.tight_layout()

# Display the chart
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Feature importance values are based on the trained "
    "Random Forest models and indicate relative contributions "
    "to the models' predictions."
)


