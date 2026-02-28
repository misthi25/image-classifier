import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
from tensorflow.keras import datasets, layers, models

# -------------------------------
# Load CIFAR-10 dataset
# -------------------------------
(training_images, training_labels), (testing_images, testing_labels) = datasets.cifar10.load_data()

# Normalize pixel values (0–255 → 0–1)
training_images = training_images / 255.0
testing_images = testing_images / 255.0

# Class names
class_names = ['Plane','Car','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']

# -------------------------------
# Show first 16 images
# -------------------------------
plt.figure(figsize=(8,8))
for i in range(16):
    plt.subplot(4,4,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(training_images[i])
    plt.xlabel(class_names[training_labels[i][0]])
plt.tight_layout()
plt.show()

# -------------------------------
# Optional: Reduce dataset size (faster CPU training)
# -------------------------------
training_images = training_images[:20000]
training_labels = training_labels[:20000]
testing_images = testing_images[:4000]
testing_labels = testing_labels[:4000]

# -------------------------------
# Load Saved Model
# -------------------------------
model = models.load_model('image_classifier.keras')

# -------------------------------
# Load and Predict Custom Image
# -------------------------------
img = cv.imread('car.jpg')

# Check if image exists
if img is None:
    print("Error: Image not found. Make sure 'horse.jpg' is in the same folder.")
else:
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
   

    plt.imshow(img)
    plt.title("Input Image")
    plt.axis("off")
    plt.show()

    prediction = model.predict(np.array([img]) / 255.0)
    index = np.argmax(prediction)

    print(f'Prediction is: {class_names[index]}')