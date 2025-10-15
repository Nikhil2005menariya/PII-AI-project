from flask import Flask, render_template, request, redirect, url_for, flash
import spacy
import os
import easyocr
import fitz  # PyMuPDF
import cv2
import numpy as np
import base64
from werkzeug.utils import secure_filename

# ------------------ CONFIGURATION ------------------
MODEL_DIR = "PII Model"  # your spaCy PII model
ALLOWED_EXTENSIONS = {"txt", "pdf", "png", "jpg", "jpeg"}

app = Flask(__name__)
app.secret_key = "replace-this-with-a-secure-key"

# Load models
nlp = spacy.load(MODEL_DIR)
reader = easyocr.Reader(['en'])

# PII replacements
REPLACEMENTS = {
    'name': '[NAME REDACTED]',
    'email': '[EMAIL REDACTED]',
    'url': '[URL REDACTED]',
    'phone': '[PHONE NUMBER REDACTED]',
    'address': '[ADDRESS REDACTED]',
    'company': '[COMPANY NAME REDACTED]',
    'credit_card': '[CREDIT CARD REDACTED]',
    'ssn': '[SSN REDACTED]'
}

# ------------------ HELPERS ------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

def get_model_predictions(text):
    """Return list of (start, end, label, text)"""
    doc = nlp(text)
    results = []
    for ent in doc.ents:
        results.append((ent.start_char, ent.end_char, ent.label_.lower(), ent.text))
    return results

def anonymize_text_from_predictions(text, predictions):
    preds_sorted = sorted(predictions, key=lambda x: x[0], reverse=True)
    anonymized = text
    for start, end, label, _ent_text in preds_sorted:
        if label in REPLACEMENTS:
            replacement = "[REDACTED]"
            anonymized = anonymized[:start] + replacement + anonymized[end:]
    return anonymized

def extract_text_from_file(file_path):
    """Extract text from txt/pdf"""
    ext = file_path.rsplit('.',1)[1].lower()
    text = ""
    if ext == "txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    elif ext == "pdf":
        try:
            doc = fitz.open(file_path)
            for page in doc:
                page_text = page.get_text()
                if page_text.strip():
                    text += page_text + "\n"
        except Exception as e:
            flash(f"Failed to read PDF: {e}")
            text = ""
    return text.strip()

def redact_image(file_path):
    """OCR image, detect PII, and redact blocks"""
    img = cv2.imread(file_path)
    results = reader.readtext(file_path, detail=1)
    print(results)

    for bbox, text, conf in results:
        if text.strip():
            predictions = get_model_predictions(text)
            if predictions:
                pts = np.array(bbox, dtype=np.int32)
                cv2.fillPoly(img, [pts], (0,0,0))

    # Convert to base64
    _, buffer = cv2.imencode('.png', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

# ------------------ ROUTES ------------------
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    text = request.form.get('text', '').strip()
    file = request.files.get('file')

    if file and file.filename != '' and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join("uploads", filename)
        os.makedirs("uploads", exist_ok=True)
        file.save(file_path)

        ext = file.filename.rsplit('.',1)[1].lower()
        if ext in {"txt", "pdf"}:
            text = extract_text_from_file(file_path)
        else:  # image
            img_base64 = redact_image(file_path)
            return render_template('result_image.html', img_base64=img_base64)

    if not text:
        flash("Please provide text or upload a valid file.")
        return redirect(url_for('index'))

    predictions = get_model_predictions(text)
    anonymized = anonymize_text_from_predictions(text, predictions)

    return render_template('result_text.html',
                           original_text=text,
                           anonymized_text=anonymized,
                           entities=predictions)

if __name__ == "__main__":
    app.run(debug=True)
