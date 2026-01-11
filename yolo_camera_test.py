import cv2
import numpy as np
import onnxruntime as ort
from sympy.codegen.ast import none

# -------- CONFIG --------
MODEL_PATH = "runs/custom_yolov8n/weights/best.onnx"
# path to your ONNX model
CLASS_NAMES = ["209_10","209_20","209_30"]  # replace with your class names
IMG_SIZE = 640  # YOLOv8 input size
CONF_THRESHOLD = 0.1
IOU_THRESHOLD = 0.45
CAMERA_INDEX = 1
# -------- HELPER FUNCTIONS --------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def preprocess(frame, img_size=IMG_SIZE):
    """Resize + pad image for YOLOv8"""
    h, w = frame.shape[:2]
    scale = img_size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(frame, (nw, nh))

    top = (img_size - nh) // 2
    bottom = img_size - nh - top
    left = (img_size - nw) // 2
    right = img_size - nw - left

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    img = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)

    return img, scale, left, top


def xywh2xyxy(x):
    y = np.zeros_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def yolov8_postprocess_classaware(output, conf_thres=0.25, iou_thres=0.45, img_shape=None):
    preds = output[0]
    if preds.ndim == 3:
        preds = preds[0]
    if preds.shape[0] == 4 + 1 + len(CLASS_NAMES):
        preds = preds.transpose(1, 0)

    boxes, scores, class_ids = [], [], []

    for det in preds:
        x, y, w, h = det[:4]
        obj_conf = sigmoid(det[4])
        class_scores = sigmoid(det[5:])
        cls_id = np.argmax(class_scores)
        conf = obj_conf * class_scores[cls_id]

        if conf > conf_thres:
            boxes.append([x, y, w, h])
            scores.append(conf)
            class_ids.append(cls_id)

    if len(boxes) == 0:
        return [], [], []

    boxes = np.array(boxes)
    boxes = xywh2xyxy(boxes)
    if img_shape is not None:
        h, w = img_shape[:2]
        boxes[:, [0,2]] *= w
        boxes[:, [1,3]] *= h
        boxes = boxes.astype(int)

    # --- CLASS-AWARE NMS ---
    keep_boxes, keep_scores, keep_class_ids = [], [], []
    for cls in np.unique(class_ids):
        cls_indices = [i for i, c in enumerate(class_ids) if c == cls]
        cls_boxes = boxes[cls_indices]
        cls_scores = [scores[i] for i in cls_indices]
        nms_indices = cv2.dnn.NMSBoxes(
            cls_boxes.tolist(),
            cls_scores,
            conf_thres,
            iou_thres
        )
        if len(nms_indices) > 0:
            nms_indices = nms_indices.flatten()
            for idx in nms_indices:
                keep_boxes.append(cls_boxes[idx])
                keep_scores.append(cls_scores[idx])
                keep_class_ids.append(cls)

    return np.array(keep_boxes), np.array(keep_scores), np.array(keep_class_ids)

def yolov8_postprocess(output,conf_thres=0.25,iou_thres=0.45, img_shape=none):
    """
    YOLOv8 ONNX postprocess
    Output shape: [1, N, 4 + num_classes]
    """
    preds = output[0]

    # Remove batch dimension
    if preds.ndim == 3:
        preds = preds[0]

    # Transpose if needed
    if preds.shape[0] == 4 + len(CLASS_NAMES):
        preds = preds.transpose(1, 0)
    #print(preds.shape)
    boxes, scores, class_ids = [], [], []

    for det in preds:
        x, y, w, h = det[:4]
        obj_conf = sigmoid(det[4])  # objectness
        class_scores = sigmoid(det[5:])  # class logits
        cls_id = np.argmax(class_scores)
        conf = obj_conf * class_scores[cls_id]  # final confidence

        # Debug
        # print(f"Detected class {cls_id}, conf={conf:.2f}")

        if conf > conf_thres:
            boxes.append([x, y, w, h])
            scores.append(float(conf))
            class_ids.append(cls_id)

    if len(boxes) == 0:
        return [], [], []

    boxes = np.array(boxes)

    # Convert xywh normalized to xyxy in pixels
    boxes = xywh2xyxy(boxes)
    if img_shape is not None:
        h, w = img_shape[:2]
        boxes[:, [0, 2]] *= w
        boxes[:, [1, 3]] *= h
        boxes = boxes.astype(int)

    # Apply NMS
    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(),
        scores,
        conf_thres,
        iou_thres
    )

    if len(indices) == 0:
        return [], [], []

    indices = indices.flatten()
    return boxes[indices], np.array(scores)[indices], np.array(class_ids)[indices]


# ================= LOAD MODEL =================
print("Loading ONNX model...")
session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)
input_name = session.get_inputs()[0].name
print("Model loaded successfully")

# ================= CAMERA =================
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("❌ Cannot open camera")
    exit()

print("🎥 Camera started — press 'q' to quit")

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    img, scale, pad_x, pad_y = preprocess(frame)  # resize + letterbox
    ort_inputs = {session.get_inputs()[0].name: img}
    output = session.run(None, ort_inputs)

    boxes, scores, class_ids = yolov8_postprocess_classaware(
        output,
        conf_thres=0.25,
        iou_thres=0.45,
        img_shape=frame.shape
    )

    for box, score, cls_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box
        label = f"{CLASS_NAMES[cls_id]} {score:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("YOLOv8 ONNX", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

