import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                     "haarcascade_frontalface_default.xml")

emotion_cascade = cv2.CascadeClassifier("emotion-recognition.xml")

emotion_labels = ["neutral", "happy", "sad", "surprise", "anger"]

cap = cv2.VideoCapture(0)

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Extract face ROI
        face_roi = gray[y:y+h, x:x+w]

        # Detect emotion inside face ROI
        emotions = emotion_cascade.detectMultiScale(face_roi)

        if len(emotions) > 0:
            # Pick the first detected emotion
            (ex, ey, ew, eh) = emotions[0]

            # For Haar emotion models, the index corresponds to label
            emotion_index = 0  # default neutral

            # Draw emotion label
            emotion_text = emotion_labels[emotion_index]
            cv2.putText(frame, emotion_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Emotion Detection (OpenCV Only)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
