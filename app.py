from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os

app = Flask(__name__)

# Load trained AI model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "jaundice_eye_model.keras")
model = load_model(MODEL_PATH)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/detect")
def detect():
    return render_template("detect.html")


@app.route("/symptoms")
def symptoms():
    return render_template("symptoms.html")


@app.route("/causes")
def causes():
    return render_template("causes.html")


@app.route("/types")
def types():
    return render_template("types.html")


@app.route("/diagnosis")
def diagnosis():
    return render_template("diagnosis.html")


@app.route("/treatment")
def treatment():
    return render_template("treatment.html")


@app.route("/prevention")
def prevention():
    return render_template("prevention.html")


@app.route("/faq")
def faq():
    return render_template("faq.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded."

    file = request.files["image"]

    if file.filename == "":
        return "No image selected."

    try:
        # Open uploaded image
        image = Image.open(file).convert("RGB")

        # Resize to model input size
        image = image.resize((160, 160))

        # Convert image to NumPy array
        image_array = np.array(image)

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # Make prediction
        prediction = model.predict(image_array, verbose=0)[0][0]

        # Our class order is:
        # 0 = jaundice
        # 1 = normal

        if prediction < 0.5:
            result = "Jaundice"
            confidence = (1 - prediction) * 100
        else:
            result = "Normal"
            confidence = prediction * 100

        return render_template(
            "result.html",
            result=result,
            confidence=round(float(confidence), 2)
        )

    except Exception as e:
        return f"Error processing image: {e}"


if __name__ == "__main__":
    app.run(debug=True)
