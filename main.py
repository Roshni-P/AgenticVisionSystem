import cv2

videoStream = cv2.VideoCapture("TrafficAtSignal.mp4")

if not videoStream.isOpened():
    print("Error reading video")
    exit()

window_name = "Agentic Vision"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# 2. Resize the display window to fit screen (e.g., 1280x720)
cv2.resizeWindow(window_name, 1280, 720) 

while videoStream.isOpened():
    ret, frame = videoStream.read()
    if not ret:
        break;

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF==ord('q'):
        break

videoStream.release()
cv2.destroyAllWindows()

