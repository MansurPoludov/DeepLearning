import numpy as np
import cv2
import imutils

NMS_THRESHOLD = 0.3
MIN_CONFIDENCE = 0.2


def pedestrian_detection(image, model, layer_names, personidz=0):
    (H, W) = image.shape[:2]
    results = []

    blob = cv2.dnn.blobFromImage(
        image, 1 / 255.0, (416, 416),
        swapRB=True, crop=False
    )

    model.setInput(blob)
    layerOutputs = model.forward(layer_names)

    boxes = []
    centroids = []
    confidences = []

    for output in layerOutputs:
        for detection in output:

            scores = detection[5:]
            classID = np.argmax(scores)
            confidence = scores[classID]

            if classID == personidz and confidence > MIN_CONFIDENCE:

                box = detection[0:4] * np.array([W, H, W, H])
                (centerX, centerY, width, height) = box.astype("int")

                x = int(centerX - (width / 2))
                y = int(centerY - (height / 2))

                boxes.append([x, y, int(width), int(height)])
                centroids.append((centerX, centerY))
                confidences.append(float(confidence))

    # Apply Non-Maximum Suppression
    idxs = cv2.dnn.NMSBoxes(boxes, confidences,
                            MIN_CONFIDENCE, NMS_THRESHOLD)

    if len(idxs) > 0:
        for i in idxs.flatten():
            (x, y) = (boxes[i][0], boxes[i][1])
            (w, h) = (boxes[i][2], boxes[i][3])

            res = (confidences[i],
                   (x, y, x + w, y + h),
                   centroids[i])
            results.append(res)

    return results


# Load COCO labels
labelsPath = "coco.names"
LABELS = open(labelsPath).read().strip().split("\n")

# YOLO files
weights_path = "yolov4-tiny.weights"
config_path = "yolov4-tiny.cfg"

# Load model
model = cv2.dnn.readNetFromDarknet(config_path, weights_path)

# FIX FOR OPENCV VERSION DIFFERENCE
layer_names = model.getLayerNames()
try:
    # For newer OpenCV versions
    layer_names = [layer_names[i - 1]
                   for i in model.getUnconnectedOutLayers()]
except:
    # For older OpenCV versions
    layer_names = [layer_names[i[0] - 1]
                   for i in model.getUnconnectedOutLayers()]

# Video file
cap = cv2.VideoCapture("streetup.mp4")

while True:
    grabbed, image = cap.read()

    if not grabbed:
        break

    image = imutils.resize(image, width=700)

    results = pedestrian_detection(
        image,
        model,
        layer_names,
        personidz=LABELS.index("person")
    )

    for res in results:
        cv2.rectangle(
            image,
            (res[1][0], res[1][1]),
            (res[1][2], res[1][3]),
            (0, 255, 0),
            2
        )

    cv2.imshow("Detection", image)

    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
