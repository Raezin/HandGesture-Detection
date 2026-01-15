import cv2
from ultralytics import YOLO
import time

model = YOLO("best.pt")  # path to your trained model

cap = cv2.VideoCapture(0)  # webcam index
if not cap.isOpened():
    raise RuntimeError("Could not access webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()
    results = model(frame, verbose=False)
    end = time.time()

    fps = 1 / (end - start)

    # Draw predictions
    annotated = results[0].plot()

    # Add FPS display
    cv2.putText(
        annotated,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    cv2.imshow("Hand Sign Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
