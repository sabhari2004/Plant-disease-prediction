import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# Define dataset paths
DATASET_DIR = "path_to_plantvillage_dataset"  # Replace with your dataset directory

# Parameters
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 25

# Data Preprocessing
def preprocess_data(dataset_dir, img_size):
    datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
    train_generator = datagen.flow_from_directory(
        dataset_dir,
        target_size=(img_size, img_size),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )
    val_generator = datagen.flow_from_directory(
        dataset_dir,
        target_size=(img_size, img_size),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
    )
    return train_generator, val_generator

# Build the Model
def build_model(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Main Function
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    train_generator, val_generator = preprocess_data(os.path.join(BASE_DIR, 'Dataset'), 128 ,128)
    num_classes = len(train_generator.class_indices)
    input_shape = (128, 128, 3)

    # Build and train the model
    model = build_model(input_shape, num_classes)

    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=[early_stopping]
    )

    # Save the model
    model.save("model.h5")
    print("model.h5")

    # Test prediction on a single image
    from tensorflow.keras.preprocessing import image

    test_image_path = os.path.join(BASE_DIR, 'Dataset', 'test', 'AppleCedarRust2.JPG')  # Replace with your test image path
    test_image = image.load_img(test_image_path, target_size=(IMG_SIZE, IMG_SIZE))
    test_image_array = image.img_to_array(test_image) / 255.0
    test_image_array = np.expand_dims(test_image_array, axis=0)

    predictions = model.predict(test_image_array)
    predicted_class = np.argmax(predictions[0])
    class_labels = {v: k for k, v in train_generator.class_indices.items()}

    print(f"Predicted Class: {class_labels[predicted_class]}")
