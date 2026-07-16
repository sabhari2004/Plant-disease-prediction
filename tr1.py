import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import Callback
import tensorflow as tf

# Ensure eager execution is enabled
tf.compat.v1.enable_eager_execution()

# Custom callback to display accuracy as percentage
class AccuracyAsPercentage(Callback):
    def on_epoch_end(self, epoch, logs=None):
        acc = logs.get('accuracy', 0) * 100  # Convert accuracy to percentage
        val_acc = logs.get('val_accuracy', 0) * 100  # Convert validation accuracy to percentage
        print(f"\nEpoch {epoch + 1}: Accuracy: {acc:.2f}%, Validation Accuracy: {val_acc:.2f}%")

# Initialize the CNN
classifier = Sequential()

# Model architecture
classifier.add(Input(shape=(128, 128, 3)))
classifier.add(Conv2D(32, (3, 3), activation='relu'))
classifier.add(MaxPooling2D(pool_size=(2, 2)))
classifier.add(Conv2D(32, (3, 3), activation='relu'))
classifier.add(MaxPooling2D(pool_size=(2, 2)))
classifier.add(Flatten())
classifier.add(Dense(units=128, activation='relu'))
classifier.add(Dense(units=10, activation='softmax'))

# Compile the model
classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Define relative dataset paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'Dataset', 'train')
VALID_DIR = os.path.join(BASE_DIR, 'Dataset', 'valid')

# Data preprocessing
train_datagen = ImageDataGenerator(rescale=1./255, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
test_datagen = ImageDataGenerator(rescale=1./255)

training_set = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(128, 128),
    batch_size=6,
    class_mode='categorical'
)

valid_set = test_datagen.flow_from_directory(
    VALID_DIR,
    target_size=(128, 128),
    batch_size=3,
    class_mode='categorical'
)

# Train the model with the custom callback
classifier.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=50,
    validation_data=valid_set,
    validation_steps=len(valid_set),
    callbacks=[AccuracyAsPercentage()]  # Add custom callback here
)

# Save the model
classifier.save("model.h5")
print("Model saved successfully!")
