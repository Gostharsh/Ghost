import cv2
import os
import numpy as np
import json

def train_face_recognizer(data_path):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    labels = []
    faces = []
    label_map = {}
    current_label = 0

    # Iterate through folders in the training directory
    for person_name in os.listdir(data_path):
        person_path = os.path.join(data_path, person_name)
        
        if os.path.isdir(person_path):
            label_map[current_label] = person_name
            for image_name in os.listdir(person_path):
                img_path = os.path.join(person_path, image_name)
                img = cv2.imread(img_path)
                
                # Skip corrupted or unreadable images
                if img is None:
                    print(f"Skipped: {img_path} (corrupted image)")
                    continue
                    
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces_detected = face_cascade.detectMultiScale(gray, 1.1, 4)

                # Only append if faces are detected
                if len(faces_detected) == 0:
                    print(f"No face detected in: {img_path}")
                    continue

                # Limit processing to the first face detected
                for (x, y, w, h) in faces_detected[:1]:  
                    faces.append(gray[y:y+h, x:x+w])
                    labels.append(current_label)
            current_label += 1

    # Check if any data was collected
    if not faces:
        print("No faces detected in the entire dataset!")
        return

    # Train the model
    recognizer.train(faces, np.array(labels))
    recognizer.save('trainer.yml')
    with open('label_map.json', 'w') as file:
        json.dump(label_map, file)
    print("Training completed successfully!")

train_face_recognizer('training_images')
