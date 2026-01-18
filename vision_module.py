import cv2
import os
import numpy as np
import json
import pyzbar.pyzbar as pyzbar
from speech_module import SpeechModule

# Initialize speech module
speech = SpeechModule()

# Load the LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
model_path = 'face_recognizer.yml'
label_map_path = 'label_map.json'

if os.path.exists(model_path) and os.path.exists(label_map_path):
    recognizer.read(model_path)
    with open(label_map_path, 'r') as f:
        label_map = json.load(f)
    print("Model and label map loaded successfully.")
else:
    print("Model or label map not found! Please train the model first.")
    exit()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

def ghost_vision():
    # Greet the user and ask for the mode using speech
    speech.speak("Hello! I'm Ghost. Which mode would you like to use today?")
    speech.speak("Say 'Face Detection', 'Smile Detection', or 'QR Code Scanning'.")

    while True:
        user_input = speech.listen().lower()

        if 'face detection' in user_input:
            mode = 'face'
            speech.speak("You selected Face Detection mode.")
            break
        elif 'smile detection' in user_input:
            mode = 'smile'
            speech.speak("You selected Smile Detection mode.")
            break
        elif 'qr code scanning' in user_input:
            mode = 'qr'
            speech.speak("You selected QR Code Scanning mode.")
            break
        else:
            speech.speak("Sorry, I didn't catch that. Please say one of the available modes.")
    
    # Start video capture
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if mode == "face":
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in faces:
                gray_face = gray[y:y+h, x:x+w]
                try:
                    label, confidence = recognizer.predict(gray_face)
                    name = label_map.get(str(label), "Unknown")
                    label_text = f"{name}" if confidence < 100 else "Unknown"
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                except cv2.error:
                    print("Model not trained correctly or face too small.")

        elif mode == "smile":
            smiles = smile_cascade.detectMultiScale(gray, 1.8, 20)
            for (x, y, w, h) in smiles:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        elif mode == "qr":
            decoded_objects = pyzbar.decode(frame)
            for obj in decoded_objects:
                points = obj.polygon
                if len(points) == 4:
                    pts = np.array(points, dtype=np.int32)
                    cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                qr_text = obj.data.decode("utf-8")
                cv2.putText(frame, qr_text, (pts[0][0], pts[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Ghost Vision", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    ghost_vision()
