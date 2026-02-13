import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

cap = cv2.VideoCapture(0)

# model load
model = load_mode(os.path.join(os.path.dirname(__file__),"emotion_model.h5"))

# labels (same order jisme train kiya tha)
emotion_labels = ['Angry', 'Happy', 'Sad', 'Surprise', 'Neutral']

# face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)
print("Webcam loop started")
while True:
    print("Frame reading...")
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48,48))
        roi = roi / 255.0
        roi = np.reshape(roi, (1,48,48,1))

        preds = model.predict(roi)
        emotion = emotion_labels[np.argmax(preds)]

        print("Detected Emotion:", emotion)  # 🔥 TERMINAL

        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
        cv2.putText(frame, emotion, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()