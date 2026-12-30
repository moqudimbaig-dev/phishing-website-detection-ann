import os
import joblib
import gradio as gr
import pandas as pd
import tensorflow as tf

# Load trained model and scaler
model = tf.keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")

# Original training feature order
feature_names = [
    'having_IP_Address', 'URL_Length', 'Shortining_Service',
    'having_At_Symbol', 'double_slash_redirecting',
    'Prefix_Suffix', 'having_Sub_Domain', 'SSLfinal_State',
    'Domain_registeration_length', 'Favicon', 'port',
    'HTTPS_token', 'Request_URL', 'URL_of_Anchor',
    'Links_in_tags', 'SFH', 'Submitting_to_email',
    'Abnormal_URL', 'Redirect', 'on_mouseover',
    'RightClick', 'popUpWidnow', 'Iframe', 'age_of_domain',
    'DNSRecord', 'web_traffic', 'Page_Rank', 'Google_Index',
    'Links_pointing_to_page', 'Statistical_report'
]

def predict_phishing(*values):
    try:
        data = pd.DataFrame([list(values)], columns=feature_names)
        scaled_data = scaler.transform(data)

        probability = float(
            model.predict(scaled_data, verbose=0)[0][0]
        )

        if probability > 0.5:
            return "LEGITIMATE WEBSITE", f"{probability * 100:.2f}%"

        return "PHISHING WEBSITE", f"{(1-probability) * 100:.2f}%"

    except Exception as e:
        return "Prediction Error", str(e)


inputs = [
    gr.Dropdown(
        choices=[-1, 0, 1],
        value=0,
        label=feature.replace("_", " ")
    )
    for feature in feature_names
]

demo = gr.Interface(
    fn=predict_phishing,
    inputs=inputs,
    outputs=[
        gr.Textbox(label="Website Classification"),
        gr.Textbox(label="Model Confidence")
    ],
    title="Phishing Website Detection Using ANN",
    description="Enter website features to detect phishing websites.",
    submit_btn="Detect Website",
    clear_btn="Clear Inputs"
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860"))
    )
