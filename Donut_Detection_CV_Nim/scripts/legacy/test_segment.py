import cv2
from src.mask_generator import detect_donuts, segment_donut

img = cv2.imread("Data/input/20260424_092041__frame_000001__left.jpg")

roi, circles = detect_donuts(img)

print("Detected:", len(circles))

vis = roi.copy()

for i, (x, y, r) in enumerate(circles):

    mask, _, _ = segment_donut(roi, x, y, r)

    cv2.imwrite(f"segment_{i:02d}.png", mask)

    cv2.circle(vis, (x, y), r, (0,255,0), 2)
    cv2.putText(
        vis,
        str(i),
        (x-10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0,0,255),
        1
    )

cv2.imwrite("all_detected.jpg", vis)

print("Done")