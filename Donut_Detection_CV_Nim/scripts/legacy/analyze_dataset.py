import cv2
import numpy as np
from pathlib import Path

INPUT = Path("Data/input")

for img_path in sorted(INPUT.glob("*")):

    img = cv2.imread(str(img_path))

    if img is None:
        continue

    h, w = img.shape[:2]

    roi = img[
        int(0.03*h):int(0.90*h),
        int(0.08*w):int(0.98*w)
    ]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    print("="*60)
    print(img_path.name)
    print("Image size:", img.shape)

    print("HSV mean:", np.mean(hsv.reshape(-1,3), axis=0))
    print("HSV std :", np.std(hsv.reshape(-1,3), axis=0))

    print("LAB mean:", np.mean(lab.reshape(-1,3), axis=0))
    print("LAB std :", np.std(lab.reshape(-1,3), axis=0))

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    print("Gray min :", gray.min())
    print("Gray max :", gray.max())
    print("Gray mean:", gray.mean())