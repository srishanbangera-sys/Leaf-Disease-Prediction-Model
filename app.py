# Import Flask for creating the web application.
from base64 import b64encode
from io import BytesIO

from flask import Flask, render_template, request

# Import TensorFlow to load the trained CNN model.
import tensorflow as tf

# Import NumPy to work with image pixel arrays.
import numpy as np

# Import PIL to open and process uploaded images.
from PIL import Image, ImageOps

# Import json to load the saved class names.
import json
from pathlib import Path


# Create the Flask application.
app = Flask(__name__)


# Use the artifacts produced by train_model.py, regardless of the launch directory.
MODEL_DIR = Path(__file__).resolve().parent / "model"
model_path = MODEL_DIR / "plant_disease_model.keras"
legacy_model_path = MODEL_DIR / "leaf_disease_model.keras"
if not model_path.is_file() and legacy_model_path.is_file():
    model_path = legacy_model_path
with (MODEL_DIR / "class_names.json").open(encoding="utf-8") as file:
    class_names = json.load(file)

# The training script writes an ordered list of distinct class-name strings.
if (
    not isinstance(class_names, list)
    or len(class_names) < 2
    or any(not isinstance(name, str) or not name.strip() for name in class_names)
    or len(set(class_names)) != len(class_names)
):
    raise ValueError("model/class_names.json must contain at least two distinct, non-empty class names.")

model = tf.keras.models.load_model(str(model_path))


# Display the available classes.
print("Number of classes:", len(class_names))


# Create a preprocessing function for uploaded images.
def preprocess_image(image):

    # Convert the image to RGB format.
    image = image.convert("RGB")

    # Resize the image to the size used during training.
    image = image.resize((128, 128))

    # Convert the image into a NumPy array.
    image_array = np.array(image)

    # Convert pixel values to float32.
    image_array = image_array.astype("float32")

    # Add batch dimension: (128,128,3) → (1,128,128,3).
    return np.expand_dims(image_array, axis=0)


# Display the home page.
@app.route("/")
def home():

    # Load index.html.
    return render_template("index.html")


# Handle image upload and prediction.
@app.route("/predict", methods=["POST"])
def predict():

    # Get the uploaded image from the form.
    file = request.files.get("image")

    # Check whether an image was selected.
    if file is None or file.filename == "":
        return "Please select an image.", 400

    # Decode in memory and render a clean preview without storing uploads.
    try:
        with Image.open(file.stream) as uploaded:
            image = ImageOps.exif_transpose(uploaded).convert("RGB")
            processed_image = preprocess_image(image)
            image.thumbnail((640, 640))
            image.info.clear()
            preview = BytesIO()
            image.save(preview, format="PNG")
    except (OSError, ValueError, Image.DecompressionBombError):
        return "Invalid image file.", 400

    image_path = "data:image/png;base64," + b64encode(preview.getvalue()).decode("ascii")

    # Get prediction probabilities from the CNN.
    predictions = model.predict(
        processed_image,
        verbose=0
    )

    # A stale label file or invalid model output must not produce a result.
    if (
        predictions.shape != (1, len(class_names))
        or not np.isfinite(predictions).all()
        or np.any((predictions < 0) | (predictions > 1))
        or not np.isclose(predictions.sum(), 1.0, atol=1e-3)
    ):
        app.logger.error("Model predictions do not match the configured classes or contain invalid probabilities.")
        return "Prediction is temporarily unavailable.", 503

    # Find the class with the highest probability.
    predicted_index = np.argmax(predictions[0])

    # Get the disease name using the predicted index.
    predicted_class = class_names[predicted_index]

    # Convert the probability into a percentage.
    confidence = predictions[0][predicted_index] * 100

    # Make the dataset class name easier to read.
    display_name = predicted_class.replace(
        "___",
        " - "
    ).replace(
        "_",
        " "
    )

    # Send the prediction result to result.html.
    return render_template(
        "result.html",
        prediction=display_name,
        confidence=round(float(confidence), 2),
        image_path=image_path
    )


# Start Flask when this file is executed directly.
if __name__ == "__main__":

    # Use Flask CLI --debug explicitly for local debugging.
    app.run()
