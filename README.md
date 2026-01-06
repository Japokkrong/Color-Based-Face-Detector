# Color-Based Face Detector (HSV)

This project implements a **real-time face detection system** using **color-based segmentation** in the **HSV color space**.  
Instead of deep learning models, it detects **skin-colored regions** from a webcam feed and draws bounding boxes around them.

This approach is lightweight, fast, and ideal for learning **classical computer vision pipelines**.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

---

## Project Overview

The system captures live video from a webcam and performs the following steps:

1. Convert frames from **BGR to HSV**
2. Segment skin-colored regions using HSV thresholds
3. Remove noise with morphological operations
4. Detect contours
5. Draw bounding boxes around large detected regions

This method works best under **controlled lighting conditions** and is intended for **educational and prototyping purposes**.

---

## Installation

Install required dependencies:

```bash
pip install opencv-python numpy
```

## File Structure

```
.
├── face_detector.py      # Main Python script
└── README.md
```

## How It Works (Pipeline)

### 1. Video Capture
The webcam is accessed using OpenCV:

```python
cap = cv2.VideoCapture(0)
```

Each frame is processed independently in real time.

### 2. Color Space Conversion (BGR → HSV)
HSV separates color from lighting, making skin detection more robust than RGB.

```python
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
```

### 3. Skin Color Segmentation
A binary mask is created using predefined HSV skin color ranges:

```python
hsv_lower = np.array([0, 48, 80], dtype=np.uint8)
hsv_upper = np.array([20, 255, 255], dtype=np.uint8)

mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
```

These values may need tuning depending on lighting and skin tone.

### 4. Noise Removal (Morphological Operations)
Morphological Closing and Opening are applied to remove noise and fill gaps:

```python
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
```

### 5. Contour Detection
Contours are extracted from the cleaned binary mask:

```python
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)
```

### 6. Face Localization
Bounding boxes are drawn around contours with sufficient area:

```python
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 1000:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
```

This filters out small noisy regions.

### 7. Visualization & Exit
The processed frame is displayed in real time:

```python
cv2.imshow("Face Detection", frame)
```

Press `q` to quit the application.

---

## Usage

Run the script:

```bash
python face_detector.py
```

**Controls:**
- `q` → Quit application

---

## Limitations

- Sensitive to lighting conditions
- May detect hands or other skin-colored objects
- Not robust to all skin tones without tuning
- Does not use facial features (not a true face detector)

---

## Best Use Cases

- Learning classical computer vision
- Rapid prototyping
- Low-resource or embedded systems
- Understanding segmentation pipelines

---

## Possible Improvements

- Adaptive HSV thresholding
- Use YCrCb color space
- Combine with Haar/CNN face verification
- Face tracking across frames
- Illumination normalization

---

## Key Concepts Used

- HSV Color Space
- Binary Thresholding
- Morphological Operations
- Contour Detection
- Real-Time Video Processing

---

## Summary

This project demonstrates how simple color-based techniques can be used to detect faces in real time.
While not production-ready, it provides a strong foundation for understanding image segmentation and object localization.