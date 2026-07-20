import cv2

from src.mask_generator import detect_donuts

img = cv2.imread(
    "Data/input/20260424_092041__frame_000001__left.jpg"
)

roi, circles = detect_donuts(img)

print("Detected:", len(circles))

for x, y, r in circles:
    cv2.circle(roi, (x, y), r, (0, 255, 0), 2)
    cv2.circle(roi, (x, y), 2, (0, 0, 255), 3)

cv2.imwrite("stage_hough.jpg", roi)