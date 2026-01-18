import cv2
import os
import numpy as np

# Load pre-trained face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
face_labels = {}

def train_face_recognizer(training_images_folder):
    faces = []
    labels = []
    label_counter = 0

    # Iterate through each folder inside the training_images folder
    for dirpath, _, filenames in os.walk(training_images_folder):
        for filename in filenames:
            if filename.endswith('.jpg') or filename.endswith('.png'):
                img_path = os.path.join(dirpath, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # Load image as grayscale
                
                # Get the label (person’s name) from the folder name
                label = label_counter
                faces.append(img)
                labels.append(label)
                face_labels[label_counter] = dirpath.split(os.sep)[-1]  # Folder name as label (person's name)
                label_counter += 1

    # Train the recognizer with collected faces and labels
    recognizer.train(faces, np.array(labels))

    # Save the trained model to a file
    recognizer.save('face_trainer.yml')

    # Optionally save label names (this will be used later for recognition)
    with open('face_labels.txt', 'w') as f:
        for label, name in face_labels.items():
            f.write(f"{label}: {name}\n")

# Run the training function
train_face_recognizer('training_images')  # Replace with your actual folder path
