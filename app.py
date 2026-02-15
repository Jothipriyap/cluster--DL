import os
import cv2
import joblib
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from utils.feature_extractor import feature_extractor

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

app = Flask(__name__)

model = joblib.load("models/best_clustering_model.pkl")
scaler = joblib.load("models/scaler.pkl")


def predict_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Unable to read image file.")
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, 0)

    feature = feature_extractor.predict(img, verbose=0)
    feature = feature.flatten().reshape(1, -1)

    scaled_feature = scaler.transform(feature)
    cluster = model.predict(scaled_feature)[0]

    return f"Assigned to Cluster: {cluster}"


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        if "image" not in request.files:
            return render_template("index.html", result="No file part", image_url=None)

        file = request.files["image"]
        if not file.filename:
            return render_template("index.html", result="No selected file", image_url=None)

        path = os.path.join("static", "test.jpg")
        file.save(path)

        try:
            result = predict_image(path)
        except Exception as exc:
            return render_template(
                "index.html",
                result=f"Error: {exc}",
                image_url=None,
            )

        image_url = f"/static/test.jpg?v={int(os.path.getmtime(path))}"
        return render_template("index.html", result=result, image_url=image_url)

    return render_template("index.html", result="Upload an Image", image_url=None)


if __name__ == "__main__":
    app.run(debug=True)
