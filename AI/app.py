from flask import Flask, render_template, request, redirect, url_for, flash
import os
import cv2
import numpy as np
import base64
import requests
from werkzeug.utils import secure_filename
from inference_sdk import InferenceHTTPClient

# ------------------ CONFIGURATION ------------------
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
UPLOAD_FOLDER = "uploads"

app = Flask(__name__)
app.secret_key = "replace-this-with-a-secure-key"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Roboflow Project
API_KEY = "VGcmqyfvwVGs9NpKPwW4"
PROJECT_ID = "pii-detection-5q42u-arfmm"
MODEL_VERSION = 1

# Try local inference server first
LOCAL_API = "http://127.0.0.1:9001"
CLOUD_API = "https://serverless.roboflow.com"

def get_client():
    try:
        # Ping local server
        r = requests.get(f"{LOCAL_API}/health", timeout=1)
        if r.status_code == 200:
            print("✅ Using Local Inference Server")
            return InferenceHTTPClient(api_url=LOCAL_API, api_key=API_KEY)
    except Exception:
        pass

    print("☁️ Falling back to Cloud API")
    return InferenceHTTPClient(api_url=CLOUD_API, api_key=API_KEY)

CLIENT = get_client()

# ------------------ HELPERS ------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def redact_image(file_path):
    """Send image to Roboflow model and redact detected blocks"""
    result = CLIENT.infer(file_path, model_id=f"{PROJECT_ID}/{MODEL_VERSION}")
    img = cv2.imread(file_path)

    for pred in result.get("predictions", []):
        x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]

        # Convert center x,y,w,h into rectangle coordinates
        x1 = int(x - w / 2)
        y1 = int(y - h / 2)
        x2 = int(x + w / 2)
        y2 = int(y + h / 2)

        # Draw black box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), -1)

    # Convert to base64 for HTML rendering
    _, buffer = cv2.imencode('.png', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

# ------------------ ROUTES ------------------
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    file = request.files.get('file')

    if not file or file.filename == '' or not allowed_file(file.filename):
        flash("Please upload a valid image file (.jpg, .jpeg, .png)")
        return redirect(url_for('index'))

    filename = secure_filename(file.filename)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    # Redact image
    img_base64 = redact_image(file_path)

    return render_template('result_image.html', img_base64=img_base64)

# ------------------ MAIN ------------------
if __name__ == "__main__":
    app.run(debug=True)
