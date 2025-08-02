import cv2
from deepface import DeepFace

def detect_emotion(frame):
    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        dominant_emotion = result[0]['dominant_emotion']
        return dominant_emotion
    except Exception as e:
        return None

def show_emotion_label(frame, emotion):
    if emotion:
        if emotion.lower() in ["happy", "smile"]:
            label = "😊 You're Happy!"
        else:
            label = f"😐 Detected Emotion: {emotion.capitalize()}"
    else:
        label = "Unable to detect emotion."

    # Display text
    cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

def main():
    cam = cv2.VideoCapture(0)
    print("Press 'q' to quit.")
    
    while True:
        ret, frame = cam.read()
        if not ret:
            break

        emotion = detect_emotion(frame)
        show_emotion_label(frame, emotion)
        
        cv2.imshow("Facial Gesture Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
