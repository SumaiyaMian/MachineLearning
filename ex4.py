import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
digits = load_digits()
X = digits.data
y = digits.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = KNeighborsClassifier(n_neighbors=5, weights="distance")
model.fit(X_train, y_train)
acc = accuracy_score(y_test, model.predict(X_test))
print(f"Model trained with accuracy {acc*100:.2f}%")
image_path = input("\nEnter your handwritten digit image filename (e.g., digit.png): ")
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    print("Error: Could not load image.")
    exit()
img = cv2.resize(img, (300, 300))
if np.mean(img) > 127:
    img = 255 - img

_, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

kernel = np.ones((3, 3), np.uint8)
img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
coords = np.column_stack(np.where(img > 0))
y_min, x_min = coords.min(axis=0)
y_max, x_max = coords.max(axis=0)
digit = img[y_min:y_max+1, x_min:x_max+1]
h, w = digit.shape
size = max(h, w)
square = np.zeros((size, size), dtype=np.uint8)
y_off = (size - h) // 2
x_off = (size - w) // 2
square[y_off:y_off+h, x_off:x_off+w] = digit
digit_8x8 = cv2.resize(square, (8, 8), interpolation=cv2.INTER_AREA)
digit_8x8 = digit_8x8 / 255.0
digit_8x8 = digit_8x8 * 16

input_data = digit_8x8.flatten().reshape(1, -1)
predicted_digit = model.predict(input_data)[0]
print(f"\nPredicted Digit: {predicted_digit}")
plt.figure(figsize=(7, 3))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Thresholded")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(digit_8x8, cmap="gray")
plt.title("8x8 Input")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.text(0.3, 0.5, str(predicted_digit), fontsize=40)
plt.title("Prediction")
plt.axis("off")

plt.tight_layout()
plt.show()