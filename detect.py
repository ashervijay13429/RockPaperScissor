from ultralytics import YOLO
import cv2
import time

pre_time = time.time()


model = YOLO('best.pt')


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break
    
    current_time = time.time()
    fps = 1/(current_time - pre_time)
    pre_time = current_time

    results = model(frame, device=0, verbose=False)

    annotated = results[0].plot()

    cv2.putText(annotated,f'FPS:{fps:.1f}',(20,40),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),2)

    cv2.imshow("Rock Paper Scissors Detector", annotated)

    name = ''

    for box in results[0].boxes:
        cls = int(box.cls[0])
        name = model.names[cls]
    print(name)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


