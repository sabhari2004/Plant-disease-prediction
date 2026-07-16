import os
print("Current working directory: ", os.getcwd())
print("Templates folder contents: ", os.listdir('templates'))

import os
print("Current working directory: ", os.getcwd())
print("Templates folder contents: ", os.listdir('templates'))

from flask import Flask, render_template, request

import numpy as np
import os

from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
filepath = os.path.join(BASE_DIR, 'model.h5')
model = load_model(filepath)
print(model)

print("Model Loaded Successfully")


def pred_tomato_dieas(plant):
    test_image = load_img(plant, target_size=(128, 128))  # load image
    print("@@ Got Image for prediction")

    test_image = img_to_array(test_image) / 255  # convert image to np array and normalize
    test_image = np.expand_dims(test_image, axis=0)  # change dimention 3D to 4D

    result = model.predict(test_image)  # predict diseased palnt or not
    print('@@ Raw result = ', result)

    pred = np.argmax(result, axis=1)
    print(pred)
    if pred == 0:
        return "Apple___Apple_scab ", 'Apple___Apple_scab.html'
    elif pred == 1:
        return "Apple___Black_rot ", 'Apple___Black_rot.html'
    elif pred == 2:
        return "Apple___Cedar_apple_rust ", 'Apple___Cedar_apple_rust.html'
    elif pred == 3:
        return "Apple___healthy", 'Apple___healthy.html'
    elif pred == 4:
        return "Blueberry___healthy", 'Blueberry___healthy.html'
    elif pred == 5:
        return "Cherry___healthy", 'Cherry___healthy.html'
    elif pred == 6:
        return "Cherry___Powdery_mildew", 'Cherry___Powdery_mildew.html'
    elif pred == 7:
        return "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot ", 'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot.html'
    elif pred == 8:
        return "Corn_(maize)___Common_rust", 'Corn_(maize)___Common_rust.html'
    elif pred == 9:
        return "Corn_(maize)___healthy", 'Corn_(maize)___healthy.html'
    elif pred == 10:
        return "Corn_(maize)___Northern_Leaf_Blight", 'Corn_(maize)___Northern_Leaf_Blight.html'
    elif pred == 11:
        return "Grape___Black_rot", 'Grape___Black_rot.html'
    elif pred == 12:
        return "Grape___Esca_(Black_Measles)", 'Grape___Esca_(Black_Measles).html'
    elif pred == 13:
        return "Grape___healthy", 'Grape___healthy.html'
    elif pred == 14:
        return "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot).html'
    elif pred == 15:
        return "Orange___Haunglongbing_(Citrus_greening)", 'Orange___Haunglongbing_(Citrus_greening).html'
    elif pred == 16:
        return "Peach___Bacterial_spot", 'Peach___Bacterial_spot.html'
    elif pred == 17:
        return "Peach___healthy", 'Peach___healthy.html'
    elif pred == 18:
        return "Pepper,_bell___Bacterial_spot", 'Pepper,_bell___Bacterial_spot.html'
    elif pred == 19:
        return "Pepper,_bell___healthy", 'Pepper,_bell___healthy.html'
    elif pred == 20:
        return "Potato___Early_blight", 'Potato___Early_blight.html'
    elif pred == 21:
        return "Potato___healthy", 'Potato___healthy.html'
    elif pred == 22:
        return "Potato___Late_blight", 'Potato___Late_blight.html'
    elif pred == 23:
        return "Raspberry___healthy", 'Raspberry___healthy.html'
    elif pred == 24:
        return "Soybean___healthy", 'Soybean___healthy.html'
    elif pred == 25:
        return "Squash___Powdery_mildew", 'Squash___Powdery_mildew.html'
    elif pred == 26:
        return "Strawberry___healthy", 'Strawberry___healthy.html'
    elif pred == 27:
        return "Strawberry___Leaf_scorch", 'Strawberry___Leaf_scorch.html'
    elif pred == 28:
        return "Tomato___Bacterial_spot", 'Tomato___Bacterial_spot.html'
    elif pred == 29:
        return "Tomato___Early_blight", 'Tomato___Early_blight.html'
    elif pred == 30:
        return "Tomato___Healthy", 'Tomato___Healthy.html'
    elif pred == 31:
        return "Tomato___Late_blight", 'Tomato___Late_blight.html'
    elif pred == 32:
        return "Tomato___Leaf_Mold", 'Tomato___Leaf_Mold.html'
    elif pred == 33:
        return "Tomato___Septoria_leaf_spot", 'Tomato___Septoria_leaf_spot.html'
    elif pred == 34:
        return "Tomato___Target_Spot", 'Tomato___Target_Spot.html'
    elif pred == 35:
        return "Tomato___mosaic_virus", 'Tomato___mosaic_virus.html'
    elif pred == 36:
        return "Tomato___Yellow_Leaf_Curl_Virus", 'Tomato___Yellow_Leaf_Curl_Virus.html'
    elif pred == 37:
        return "Tomato___Two-spotted_spider_mite", 'Tomato___Two-spotted_spider_mite.html'


# Create flask instance
app = Flask(__name__)


# render index.html page
@app.route("/", methods=['GET', 'POST'])
def home():
    return render_template('index.html')


# get input image from client then predict class and render respective .html page for solution
@app.route("/predict", methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        file = request.files['image']  # fet input
        filename = file.filename
        print("@@ Input posted = ", filename)

        upload_folder = os.path.join(BASE_DIR, 'static', 'upload')
        if not os.path.exists(upload_folder):
            os.makedirs(upload_folder)
        file_path = os.path.join(upload_folder, filename)
        file.save(file_path)

        print("@@ Predicting class......")
        pred, output_page = pred_tomato_dieas(plant=file_path)

        return render_template(output_page, pred_output=pred, user_image=file_path)


# For local system & cloud
if __name__ == "__main__":
    app.run(threaded=False, port=8080)