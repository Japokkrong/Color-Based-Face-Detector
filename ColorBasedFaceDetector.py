import cv2
import numpy as np

# --- Parameters: tune these for your lighting/skin ---
hsv_lower = np.array([0, 48, 80], dtype=np.uint8)   # Lower HSV bound for skin
hsv_upper = np.array([20, 255, 255], dtype=np.uint8) # Upper HSV bound for skin

cameraNo = 0
cap = cv2.VideoCapture(cameraNo)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Convert to HSV and create mask
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

        # 2. Morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

        # 3. Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 4. Draw bounding boxes for large enough contours
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1000:  # Filter small regions
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show result
        cv2.imshow('Face Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()