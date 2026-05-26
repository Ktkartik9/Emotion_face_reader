import cv2
from deepface import DeepFace
import time

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam open nahi ho raha.")
    exit()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

last_emotion = "Detecting..."
last_confidence = 0
frame_count = 0

print("Emotion Detector started")
print("Press 'q' to quit.")


while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Frame read nahi ho raha")
        break

    frame_count += 1

    frame = cv2.flip(frame, 1)

    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        
        face_roi = frame[y:y + h, x:x + w]

        
        if frame_count % 10 == 0:
            try:
                result = DeepFace.analyze(
                    face_roi,
                    actions=["emotion"],
                    enforce_detection=False
                )

                emotion_data = result[0]["emotion"]
                last_emotion = result[0]["dominant_emotion"]
                last_confidence = emotion_data[last_emotion]

            except Exception as e:
                last_emotion = "Unknown"
                last_confidence = 0

        
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        label = f"{last_emotion} ({last_confidence:.1f}%)"

        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    
    if len(faces) == 0:
        cv2.putText(
            frame,
            "No face detected",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    
    cv2.imshow("Emotion Face Reader", frame)

    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()