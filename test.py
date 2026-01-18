# Load the trained model
recognizer.read('face_trainer.yml')

# Load the label file (optional, if needed)
face_labels = {}
with open('face_labels.txt', 'r') as f:
    for line in f.readlines():
        label, name = line.strip().split(':')
        face_labels[int(label)] = name.strip()

# Detect faces and recognize them
def recognize_face(face_image):
    gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    label, confidence = recognizer.predict(gray_face)

    if confidence < 100:
        name = face_labels.get(label, "Unknown")
        return name, confidence
    else:
        return "Unknown", confidence

