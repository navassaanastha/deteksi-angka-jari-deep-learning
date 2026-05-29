import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("modell_jari.h5")
class_names = ['0', '1', '2', '3', '4', '5']

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Kotak area tangan
    x1, y1 = 150, 80
    x2, y2 = 500, 430

    roi = frame[y1:y2, x1:x2]

    # Deteksi warna kulit
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([25, 255, 255], dtype=np.uint8)

    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

    skin_pixels = cv2.countNonZero(skin_mask)
    total_pixels = roi.shape[0] * roi.shape[1]
    skin_ratio = skin_pixels / total_pixels

    # Gambar kotak
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    if skin_ratio < 0.03:
        text = "Tidak Terdeteksi"
    else:
        img = cv2.resize(roi, (224, 224))
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)

        predicted_index = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        predicted_class = class_names[predicted_index]

        if confidence < 70:
            text = "Jari: Tidak Terdeteksi"
        else:
            text = f"Jari: {predicted_class} ({confidence:.2f}%)"

    cv2.putText(
        frame,
        text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Deteksi Jari", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()