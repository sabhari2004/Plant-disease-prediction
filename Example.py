import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model

import os
# Define the file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model.h5')
test_image_path = os.path.join(BASE_DIR, 'Dataset', 'test', 'CornCommonRust1.JPG')

# Load the trained model
try:
    model = load_model(model_path)
    print("Model Loaded Successfully")
except Exception as e:
    print(f"Error loading the model: {e}")
    exit()

# Load and preprocess the image
try:
    # Read the image
    image = cv2.imread(test_image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {test_image_path}")

    # Resize the image to match the input size of the model
    resized_image = cv2.resize(image, (128, 128))

    # Convert the image to a numpy array and normalize
    image_array = img_to_array(resized_image) / 255.0

    # Expand dimensions to match model input
    input_image = np.expand_dims(image_array, axis=0)

    print("Image Loaded and Preprocessed Successfully")
except Exception as e:
    print(f"Error processing the image: {e}")
    exit()

# Predict the class of the leaf
try:
    prediction = model.predict(input_image)
    print("Prediction Completed")

    # Get the index of the highest probability
    pred_class = np.argmax(prediction, axis=1)[0]

    # Define the class labels
    class_labels = [
        "Apple__Apple_scab",
        "Apple__Black_rot",
        "Apple__Cedar_apple_rust",
        "Apple__healthy",
        "Blueberry__healthy",
        "Cherry_(including_sour)__healthy",
        "Cherry_(including_sour)__Powdery_mildew",
        "Corn_(maize)__Cercospora_leaf_spot_Gray_leaf_spot",
        "Corn_(maize)__Common_rust",
        "Corn_(maize)__healthy",
        "Corn_(maize)__Northern_Leaf_Blight",
        "Grape__Black_rot",
        "Grape__Esca_(Black_Measles)",
        "Grape__healthy",
        "Grape__Leaf_blight_(Isariopsis_Leaf_Spot)",
        "Orange__Haunglongbing_(Citrus_greening)",
        "Peach__Bacterial_spot",
        "Peach__healthy",
        "Pepper,_bell__Bacterial_spot",
        "Pepper,_bell__healthy",
        "Potato__Early_blight",
        "Potato__healthy",
        "Potato__Late_blight",
        "Raspberry__healthy",
        "Soybean__healthy",
        "Squash__Powdery_mildew",
        "Strawberry__healthy",
        "Strawberry__Leaf_scorch",
        "Tomato__Bacterial_spot",
        "Tomato__Early_blight",
        "Tomato__healthy",
        "Tomato__Late_blight",
        "Tomato__Leaf_Mold",
        "Tomato__Septoria_leaf_spot",
        "Tomato__Spider_mites_Two-spotted_spider_mite",
        "Tomato__Target_Spot", "Tomato__Tomato_mosaic_virus",
        "Tomato__Tomato_Yellow_Leaf_Curl_Virus"
    ]

    # Output the result
    if pred_class < len(class_labels):
        print(f"Predicted Class: {class_labels[pred_class]}")
    else:
        print("Predicted Class is out of range.")
except Exception as e:
    print(f"Error during prediction: {e}")
