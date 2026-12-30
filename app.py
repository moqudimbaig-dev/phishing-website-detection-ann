
import json
import joblib
import gradio as gr
import pandas as pd
import tensorflow as tf

# Load trained model and preprocessing files
model = tf.keras.models.load_model("phishing_model.keras")
scaler = joblib.load("scaler.pkl")

with open("features.json", "r") as f:
    feature_names = json.load(f)


# Prediction function
def predict_phishing(*values):

    try:
        # Convert user inputs into DataFrame
        input_data = pd.DataFrame(
            [list(values)],
            columns=feature_names
        )

        # Apply the same scaling used during training
        scaled_data = scaler.transform(input_data)

        # ANN prediction
        probability = float(
            model.predict(scaled_data, verbose=0)[0][0]
        )

        # Classify result
        if probability > 0.5:
            result = "LEGITIMATE WEBSITE"
            confidence = probability * 100
        else:
            result = "PHISHING WEBSITE"
            confidence = (1 - probability) * 100

        return result, f"{confidence:.2f}%"

    except Exception as e:
        return "Prediction Error", str(e)


# Create input fields for all 30 features
inputs = [
    gr.Dropdown(
        choices=[-1, 0, 1],
        value=0,
        label=feature.replace("_", " ")
    )
    for feature in feature_names
]


# Create web application
demo = gr.Interface(
    fn=predict_phishing,
    inputs=inputs,
    outputs=[
        gr.Textbox(label="Website Classification"),
        gr.Textbox(label="Model Confidence")
    ],
    title="Phishing Website Detection Using ANN",
    description=(
        "Enter the 30 website features to predict "
        "whether a website is Phishing or Legitimate."
    ),
    submit_btn="Detect Website",
    clear_btn="Clear Inputs"
)


# Launch application
if __name__ == "__main__":
    demo.launch()

