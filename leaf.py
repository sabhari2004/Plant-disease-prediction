from flask import Flask, render_template, request
import numpy as np
import os
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model

# Path to the model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
filepath = os.path.join(BASE_DIR, 'model.keras')
model = load_model(filepath)
print(model)

print("Model Loaded Successfully")


# Prediction function
def pred_tomato_dieas(tomato_plant):
    test_image = load_img(tomato_plant, target_size=(128, 128))  # load image
    print("@@ Got Image for prediction")

    test_image = img_to_array(test_image) / 255  # convert image to np array and normalize
    test_image = np.expand_dims(test_image, axis=0)  # change dimension from 3D to 4D

    result = model.predict(test_image)  # predict diseased plant or not
    print('@@ Raw result = ', result)

    pred = np.argmax(result, axis=1)
    print(pred)

    # Match prediction index with the corresponding disease and solution page
    disease_dict = {
        0: ("Apple___Apple_scab disease", 'Apple___Apple_scab.html'),
        1: ("Apple___Black_rot disease", 'Apple___Black_rot.html'),
        2: ("Apple___Cedar_apple_rust disease", 'Apple___Cedar_apple_rust.html'),
        3: ("Apple___healthy", 'Apple___healthy.html'),
        4: ("Blueberry___healthy", 'Blueberry___healthy.html'),
        5: ("Cherry___healthy", 'Cherry___healthy.html'),
        6: ("Cherry___Powdery_mildew", 'Cherry___Powdery_mildew.html'),
        7: ("Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot disease",
            'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot.html'),
        8: ("Corn_(maize)___Common_rust", 'Corn_(maize)___Common_rust.html'),
        9: ("Corn_(maize)___healthy", 'Corn_(maize)___healthy.html'),
        10: ("Corn_(maize)___Northern_Leaf_Blight", 'Corn_(maize)___Northern_Leaf_Blight.html'),
        11: ("Grape___Black_rot", 'Grape___Black_rot.html'),
        12: ("Grape___Esca_(Black_Measles)", 'Grape___Esca_(Black_Measles).html'),
        13: ("Grape___healthy", 'Grape___healthy.html'),
        14: ("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot).html'),
        15: ("Orange___Haunglongbing_(Citrus_greening)", 'Orange___Haunglongbing_(Citrus_greening).html'),
        16: ("Peach___Bacterial_spot", 'Peach___Bacterial_spot.html'),
        17: ("Peach___healthy", 'Peach___healthy.html'),
        18: ("Pepper,_bell___Bacterial_spot", 'Pepper,_bell___Bacterial_spot.html'),
        19: ("Pepper,_bell___healthy", 'Pepper,_bell___healthy.html'),
        20: ("Potato___Early_blight", 'Potato___Early_blight.html'),
        21: ("Potato___healthy", 'Potato___healthy.html'),
        22: ("Potato___Late_blight", 'Potato___Late_blight.html'),
        23: ("Raspberry___healthy", 'Raspberry___healthy.html'),
        24: ("Soybean___healthy", 'Soybean___healthy.html'),
        25: ("Squash___Powdery_mildew", 'Squash___Powdery_mildew.html'),
        26: ("Strawberry___healthy", 'Strawberry___healthy.html'),
        27: ("Strawberry___Leaf_scorch", 'Strawberry___Leaf_scorch.html'),
        28: ("Tomato___Bacterial_spot", 'Tomato___Bacterial_spot.html'),
        29: ("Tomato___Early_blight", 'Tomato___Early_blight.html'),
        30: ("Tomato___Healthy", 'Tomato___Healthy.html'),
        31: ("Tomato___Late_blight", 'Tomato___Late_blight.html'),
        32: ("Tomato___Leaf_Mold", 'Tomato___Leaf_Mold.html'),
        33: ("Tomato___Septoria_leaf_spot", 'Tomato___Septoria_leaf_spot.html'),
        34: ("Tomato___Target_Spot", 'Tomato___Target_Spot.html'),
        35: ("Tomato___mosaic_virus", 'Tomato___mosaic_virus.html'),
        36: ("Tomato___Yellow_Leaf_Curl_Virus", 'Tomato___Yellow_Leaf_Curl_Virus.html'),
        37: ("Tomato___Two-spotted_spider_mite", 'Tomato___Two-spotted_spider_mite.html')
    }

    return disease_dict.get(pred[0], ("Unknown disease", 'default.html'))  # Default in case of unexpected prediction


# Flask instance
app = Flask(__name__, template_folder='templates')


# Home route
@app.route("/", methods=['GET', 'POST'])
def home():
    return render_template('index.html')


# Prediction route
@app.route("/predict", methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        file = request.files.get('image')
        if not file:
            return render_template('default.html', pred_output="No image provided")

        filename = file.filename
        print("@@ Input posted = ", filename)

        # Ensure upload folder exists
        upload_folder = os.path.join(BASE_DIR, 'static', 'upload')
        if not os.path.exists(upload_folder):
            os.makedirs(upload_folder)

        # Save file
        file_path = os.path.join(upload_folder, filename)
        file.save(file_path)

        print("@@ Predicting class......")
        pred, output_page = pred_tomato_dieas(tomato_plant=file_path)

        return render_template(output_page, pred_output=pred, user_image=file_path)


# Run Flask app
if __name__ == "__main__":
    app.run(threaded=False, port=8080)
