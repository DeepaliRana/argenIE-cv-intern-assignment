import cv2
import numpy as np
import argparse

# ---------------- Argument Parser ----------------
parser = argparse.ArgumentParser(description="Object Detection and Tracking using ORB")
parser.add_argument('--source', type=str, default='camera', choices=['camera', 'video'],
                    help='Use camera or video file')
parser.add_argument('--path', type=str, help='Path to video file (required if source is video)')
args = parser.parse_args()

# ---------------- Load Template Image ----------------
template = cv2.imread('template.jpg', cv2.IMREAD_GRAYSCALE)

if template is None:
    raise IOError("template.jpg not found. Make sure it is in the same folder.")

# ---------------- ORB Detector ----------------
orb = cv2.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(template, None)

# ---------------- Video Source ----------------
if args.source == 'camera':
    cap = cv2.VideoCapture(0)
else:
    if args.path is None:
        raise ValueError("Please provide --path for video source")
    cap = cv2.VideoCapture(args.path)

# ---------------- Matcher ----------------
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# ---------------- Main Loop ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp2, des2 = orb.detectAndCompute(gray, None)

    if des2 is not None:
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) > 10:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

            if M is not None:
                h, w = template.shape
                pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
                dst = cv2.perspectiveTransform(pts, M)
                frame = cv2.polylines(frame, [np.int32(dst)], True, (0, 255, 0), 3)

    cv2.imshow("Object Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
