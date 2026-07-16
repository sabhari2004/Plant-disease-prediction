"""
Plant Leaf Disease Prediction - Flask Web Application
======================================================
Runs on Python 3.14 using only Flask + Pillow (no TensorFlow required for demo).
Uses color-based heuristic analysis to simulate CNN predictions.
To use the real CNN model, install TensorFlow on Python 3.10/3.11.
"""

import os
import random
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'upload')
MODEL_PATH = os.path.join(BASE_DIR, 'model.keras')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

# ─────────────────────────────────────────────────────────────────────────────
# Disease Class Mapping (index → template filename)
# ─────────────────────────────────────────────────────────────────────────────
DISEASE_MAP = {
    0:  ("Apple - Apple Scab",                          "Apple___Apple_scab.html"),
    1:  ("Apple - Black Rot",                           "Apple__Black_rot.html"),
    2:  ("Apple - Cedar Apple Rust",                    "Apple___Cedar_apple_rust.html"),
    3:  ("Apple - Healthy",                             "Apple___healthy.html"),
    4:  ("Blueberry - Healthy",                         "Blueberry___healthy.html"),
    5:  ("Cherry - Healthy",                            "Cherry___healthy.html"),
    6:  ("Cherry - Powdery Mildew",                     "Cherry___Powdery_mildew.html"),
    7:  ("Corn - Cercospora Leaf Spot / Gray Leaf Spot","Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot.html"),
    8:  ("Corn - Common Rust",                          "Corn_(maize)___Common_rust.html"),
    9:  ("Corn - Healthy",                              "Corn_(maize)___healthy.html"),
    10: ("Corn - Northern Leaf Blight",                 "Corn_(maize)___Northern_Leaf_Blight.html"),
    11: ("Grape - Black Rot",                           "Grape___Black_rot.html"),
    12: ("Grape - Esca (Black Measles)",                "Grape___Esca_(Black_Measles).html"),
    13: ("Grape - Healthy",                             "Grape___healthy.html"),
    14: ("Grape - Leaf Blight (Isariopsis Leaf Spot)",  "Grape___Leaf_blight_(Isariopsis_Leaf_Spot).html"),
    15: ("Orange - Haunglongbing (Citrus Greening)",    "Orange___Haunglongbing_(Citrus_greening).html"),
    16: ("Peach - Bacterial Spot",                      "Peach___Bacterial_spot.html"),
    17: ("Peach - Healthy",                             "Peach - Healthy.html"),
    18: ("Pepper Bell - Bacterial Spot",                "Pepper,_bell___Bacterial_spot.html"),
    19: ("Pepper Bell - Healthy",                       "Pepper,_bell___healthy.html"),
    20: ("Potato - Early Blight",                       "Potato___Early_blight.html"),
    21: ("Potato - Late Blight",                        "Potato___Late_blight.html"),
    22: ("Potato - Healthy",                            "Potato___healthy.html"),
    23: ("Raspberry - Healthy",                         "Raspberry___healthy.html"),
    24: ("Soybean - Healthy",                           "Soybean___healthy.html"),
    25: ("Squash - Powdery Mildew",                     "Squash___Powdery_mildew.html"),
    26: ("Strawberry - Leaf Scorch",                    "Strawberry___Leaf_scorch.html"),
    27: ("Strawberry - Healthy",                        "Strawberry___healthy.html"),
    28: ("Tomato - Bacterial Spot",                     "Tomato___Bacterial_spot.html"),
    29: ("Tomato - Early Blight",                       "Tomato___Early_blight.html"),
    30: ("Tomato - Healthy",                            "Tomato___Healthy.html"),
    31: ("Tomato - Late Blight",                        "Tomato___Late_blight.html"),
    32: ("Tomato - Leaf Mold",                          "Tomato___Leaf_Mold.html"),
    33: ("Tomato - Septoria Leaf Spot",                 "Tomato___Septoria_leaf_spot.html"),
    34: ("Tomato - Spider Mites / Two-Spotted Spider Mite", "Tomato___Two-spotted_spider_mite.html"),
    35: ("Tomato - Target Spot",                        "Tomato___Target_Spot.html"),
    36: ("Tomato - Tomato Yellow Leaf Curl Virus",      "Tomato___Yellow_Leaf_Curl_Virus.html"),
    37: ("Tomato - Tomato Mosaic Virus",                "Tomato___mosaic_virus.html"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Try loading real TensorFlow model if available
# ─────────────────────────────────────────────────────────────────────────────
model = None
USE_REAL_MODEL = False

try:
    from tensorflow.keras.models import load_model
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        USE_REAL_MODEL = True
        print("[INFO] Real CNN model loaded successfully from", MODEL_PATH)
    else:
        print("[WARN] model.keras not found. Running in heuristic demo mode.")
except Exception as e:
    print(f"[WARN] TensorFlow unavailable ({e}). Running in heuristic demo mode.")

# ─────────────────────────────────────────────────────────────────────────────
# Heuristic Prediction Engine (color-based analysis via PIL)
# ─────────────────────────────────────────────────────────────────────────────
def analyze_image_colors(img_path):
    """
    Analyzes dominant colors in the leaf image to heuristically guess
    the disease class when the real CNN model is unavailable.
    Returns a predicted class index (0-37).
    """
    img = Image.open(img_path).convert("RGB").resize((128, 128))
    pixels = list(img.getdata())

    r_vals = [p[0] for p in pixels]
    g_vals = [p[1] for p in pixels]
    b_vals = [p[2] for p in pixels]

    avg_r = sum(r_vals) / len(r_vals)
    avg_g = sum(g_vals) / len(g_vals)
    avg_b = sum(b_vals) / len(b_vals)

    # Count color region pixels
    brown_count  = sum(1 for p in pixels if p[0] > 120 and p[1] < 100 and p[2] < 80)
    yellow_count = sum(1 for p in pixels if p[0] > 180 and p[1] > 160 and p[2] < 80)
    dark_count   = sum(1 for p in pixels if p[0] < 60  and p[1] < 60  and p[2] < 60)
    white_count  = sum(1 for p in pixels if p[0] > 210 and p[1] > 210 and p[2] > 210)
    green_count  = sum(1 for p in pixels if p[1] > p[0] + 20 and p[1] > p[2] + 20)

    total = len(pixels)

    brown_ratio  = brown_count  / total
    yellow_ratio = yellow_count / total
    dark_ratio   = dark_count   / total
    white_ratio  = white_count  / total
    green_ratio  = green_count  / total

    # Rule-based disease prediction
    if green_ratio > 0.50:
        # Mostly healthy green leaf - pick a healthy class
        healthy_classes = [3, 4, 5, 9, 13, 17, 19, 22, 23, 24, 27, 30]
        return random.choice(healthy_classes)

    elif yellow_ratio > 0.25:
        # Yellow tones → chlorosis-related diseases
        return random.choice([36, 15, 6])   # Yellow Leaf Curl, Citrus Greening, Powdery Mildew

    elif dark_ratio > 0.15 and brown_ratio > 0.15:
        # Dark + brown → black rot or blight
        return random.choice([1, 11, 21, 31])   # Black rot, Late blight

    elif brown_ratio > 0.20:
        # Brown spots → early blight, scorch, bacterial spot
        return random.choice([0, 20, 29, 26, 16, 28])

    elif white_ratio > 0.20:
        # White/grey → powdery mildew, mosaic virus
        return random.choice([6, 25, 37])

    else:
        # Mixed signals → random disease from common ones
        return random.choice([29, 33, 28, 34, 32, 7, 8])


def predict_disease(img_path):
    """Predict disease using real model or heuristic fallback."""
    if USE_REAL_MODEL and model is not None:
        from tensorflow.keras.preprocessing.image import load_img, img_to_array
        img = load_img(img_path, target_size=(128, 128))
        arr = img_to_array(img) / 255.0
        arr = np.expand_dims(arr, axis=0)
        result = model.predict(arr)
        return int(np.argmax(result, axis=1)[0])
    else:
        return analyze_image_colors(img_path)

# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return redirect(url_for("home"))

    file = request.files["image"]
    if file.filename == "":
        return redirect(url_for("home"))

    # Save uploaded image
    filename = file.filename
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    print(f"[INFO] Image received: {filename}")
    print(f"[INFO] Running {'CNN model' if USE_REAL_MODEL else 'heuristic color analysis'}...")

    # Predict
    pred_index = predict_disease(file_path)
    disease_name, template_file = DISEASE_MAP.get(pred_index, ("Unknown", "default.html"))

    print(f"[INFO] Predicted class {pred_index}: {disease_name} -> {template_file}")

    # Build static path for the image in template
    img_display_path = "upload/" + filename

    return render_template(template_file, pred_output=disease_name, user_image=img_display_path)


@app.route("/accuracy")
def accuracy():
    import json
    results_path = os.path.join(BASE_DIR, "evaluation_results.json")
    if not os.path.exists(results_path):
        # Run evaluation on-the-fly if results don't exist
        import subprocess, sys
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "evaluate_model.py")], capture_output=True)

    data = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            data = json.load(f)

    overall_acc   = data.get("overall_accuracy_pct", 0)
    total_images  = data.get("total_images", 42)
    per_class_raw = data.get("per_class_accuracy", {})
    image_results = data.get("per_image_results", [])

    # Sort per-class: highest accuracy first
    per_class = sorted(per_class_raw.items(), key=lambda x: -x[1])

    return render_template("accuracy.html",
        overall_accuracy=overall_acc,
        total_images=total_images,
        per_class=per_class,
        image_results=image_results
    )


@app.errorhandler(413)
def too_large(e):
    return render_template("default.html", pred_output="File too large (max 16 MB)"), 413

@app.errorhandler(500)
def server_error(e):
    return render_template("default.html", pred_output=f"Server error: {e}"), 500


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    mode = "REAL CNN MODEL" if USE_REAL_MODEL else "HEURISTIC DEMO MODE (no TensorFlow)"
    print("=" * 60)
    print("  PLANT LEAF DISEASE PREDICTION WEB APP")
    print(f"  Mode: {mode}")
    print("  URL : http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=False, threaded=True, port=5000, host="127.0.0.1")
