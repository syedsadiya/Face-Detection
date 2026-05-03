import cv2
import numpy as np
import os
import urllib.request

# -----------------------------
# Download DNN model if not exists
# -----------------------------
def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)

prototxt_url = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt"
model_url = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

download_file(prototxt_url, "deploy.prototxt")
download_file(model_url, "res10_300x300_ssd_iter_140000.caffemodel")


# -----------------------------
# Haar Cascade Method
# -----------------------------
def detect_faces_haar(image_path):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow("Haar Cascade Face Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# -----------------------------
# DNN Method
# -----------------------------
def detect_faces_dnn(image_path):
    prototxt = "deploy.prototxt"
    model = "res10_300x300_ssd_iter_140000.caffemodel"

    net = cv2.dnn.readNetFromCaffe(prototxt, model)

    img = cv2.imread('Aruna.jpg')
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")

    h, w = img.shape[:2]

    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"{confidence:.2f}"
            cv2.putText(img, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

    cv2.imshow("DNN Face Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    image_path = r"D:\GTMW\CV&ML Lab\Aruna.jpg"   # Use your uploaded image path

    print("Running Haar Cascade...")
    detect_faces_haar(image_path)

    print("Running DNN...")
    detect_faces_dnn(image_path)
