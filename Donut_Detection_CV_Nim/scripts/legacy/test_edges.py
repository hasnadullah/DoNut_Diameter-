import cv2

image = cv2.imread(
    "Data/input/20260424_092041__frame_000001__left.jpg"
)

h, w = image.shape[:2]

roi = image[
    int(0.02*h):int(0.83*h),
    int(0.08*w):int(0.98*w)
]

lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

L, A, B = cv2.split(lab)

clahe = cv2.createCLAHE(
    clipLimit=2.5,
    tileGridSize=(8,8)
)

L = clahe.apply(L)

gray = L

gray = cv2.medianBlur(gray, 5)

edges = cv2.Canny(
    gray,
    70,
    150
)

cv2.imwrite(
    "stage3_edges.jpg",
    edges
)

print("Done")