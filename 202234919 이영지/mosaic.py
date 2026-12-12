import cv2
import numpy as np

# read image
img = cv2.imread('images/ki.jpg')
if img is None:
    raise FileNotFoundError("이미지를 불러올 수 없습니다. 파일 경로를 확인하세요.")

height, width, channel = img.shape
print('original image shape:', height, width, channel)

# get blob from image
blob = cv2.dnn.blobFromImage(img, 1 / 255, (416, 416), (0, 0, 0), swapRB=True, crop=False)
print('blob shape:', blob.shape)

# read coco object names
with open("coco.names", "r", encoding="utf-8") as f:
    classes = [line.strip() for line in f.readlines()]

print('number of classes =', len(classes))

# load pre-trained yolo model from configuration and weight files
net = cv2.dnn.readNetFromDarknet('yolov3.cfg', 'yolov3.weights')
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
print('output layers:', output_layers)

# detect objects
net.setInput(blob)
outs = net.forward(output_layers)

class_ids = []
confidence_scores = []
boxes = []

for out in outs:
    for detection in out:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > 0.5:
            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w = int(detection[2] * width)
            h = int(detection[3] * height)

            x = int(center_x - w / 2)
            y = int(center_y - h / 2)

            boxes.append([x, y, w, h])
            confidence_scores.append(float(confidence))
            class_ids.append(class_id)

print('number of detected objects =', len(boxes))

# non maximum suppression
indices = cv2.dnn.NMSBoxes(boxes, confidence_scores, 0.5, 0.4)
print('number of final objects =', len(indices))



# 모자이크 함수 : 지정 영역 모자이크 처리
def apply_mosaic(image, x1, y1, x2, y2, mosaic_level=12):
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return image

    roi_h, roi_w = roi.shape[:2]
    small_w = max(1, roi_w // mosaic_level)
    small_h = max(1, roi_h // mosaic_level)

    # 모자이크 적용
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    mosaic = cv2.resize(small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
    image[y1:y2, x1:x2] = mosaic
    return image


# 모자이크할 대상 클래스 지정 (예: {"person"} 또는 전체 대상이면 None)
target_classes = {"person"}
mosaic_level = 12  # 숫자가 클수록 모자이크 알갱이가 커짐

# 원본을 유지하고 싶다면 result_img = img.copy() 사용
result_img = img.copy()

if len(indices) > 0:
    for i in indices.flatten():
        x, y, w, h = boxes[i]
        label = str(classes[class_ids[i]])
        print(f'class {label} detected at {x}, {y}, {w}, {h}')

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        if target_classes is None or label in target_classes:
            apply_mosaic(result_img, x1, y1, x2, y2, mosaic_level=mosaic_level)


# show
cv2.imshow('Mosaic Result', result_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# save
cv2.imwrite('images/mosaic_result5.jpg', result_img)
