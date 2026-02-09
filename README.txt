# Object Detection and Tracking using OpenCV

This project is developed as part of the **ARGenie Computer Vision Intern Assignment**.

The objective of this project is to detect and track a given reference object in a live camera feed or a video using **Python and OpenCV**, without using any deep learning models.

---

## Approach Used

- A reference image of the object is taken as a template.
- ORB (Oriented FAST and Rotated BRIEF) is used to detect keypoints and extract features from the template image.
- For each frame of the video or live camera feed, ORB features are extracted.
- Features from the template and the current frame are matched using a Brute Force matcher.
- Homography is calculated using RANSAC to locate the object.
- A green bounding box is drawn around the detected object.

This approach works in real time and can handle changes in scale and rotation.

---

## Technologies Used

- Python 3
- OpenCV
- NumPy

---

## How to Run the Project

### 1. Install required libraries
```bash
pip install opencv-python numpy
