import cv2
import numpy as np
import onnxruntime as ort

# ------------------------
# CONFIG
# ------------------------
MODEL_PATH = "runs/custom_yolov8n/weights/best.onnx"
CONF_THRESH = 0.15  # confidence threshold
CLASSES = ["209_10","209_20","209_30"]

# ------------------------
# INIT CAMERA
# ------------------------
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
cap.set(cv2.CAP_PROP_FPS, 30)

# ------------------------
# INIT ONNX
# ------------------------
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape  # [1,3,H,W]
_, _, H, W = input_shape
print(f"YOLO model input size: width={W}, height={H}")
# ------------------------
# HELPER FUNCTIONS
# ------------------------
def preprocess(frame):
    img = cv2.resize(frame, (W, H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)[None]  # [1,3,H,W]
    return img

# ------------------------
# MAIN LOOP
# ------------------------
while True:
    ret, frame = cap.read()
    print(frame.shape)
    if not ret:
        break

    img = preprocess(frame)
    preds = session.run(None, {input_name: img})[0][0]  # [num_boxes, 85]

    # Extract boxes, scores, classes
    boxes = preds[:, :4]  # x, y, w, h (center format)
    scores = preds[:, 4] * np.max(preds[:, 5:], axis=1)  # objectness * class score
    classes = np.argmax(preds[:, 5:], axis=1)

    # Filter by confidence
    mask = scores > CONF_THRESH
    boxes = boxes[mask]
    scores = scores[mask]
    classes = classes[mask]
    print(f"boxes shape: {boxes.shape}")
    print(f"mask shape: {mask.shape}")

   # Original frame size
    orig_h, orig_w = frame.shape[:2]
    print(f"Camera frame size: width={orig_w}, height={orig_h}")
   # Scale factors
    scale_w = orig_w / W
    scale_h = orig_h / H

    # Convert x,y,w,h -> x1,y1,x2,y2
    x, y, w, h = boxes.T
    x1 = ((x - w / 2) * scale_w).astype(int)
    y1 = ((y - h / 2) * scale_h).astype(int)
    x2 = ((x + w / 2) * scale_w).astype(int)
    y2 = ((y + h / 2) * scale_h).astype(int)
   

    print(f"x1={x1}, y1={y1}, x2={x2}, y2={y2}")

    # Draw boxes
    for i in range(len(x1)):
        cls_id = classes[i]
        label = CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id)
        conf = scores[i]
        cv2.rectangle(frame, (x1[i], y1[i]), (x2[i], y2[i]), (0, 255, 0), 2)
        cv2.putText(
            frame, f"{label} {conf:.2f}", (x1[i], y1[i]-5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1
        )

    cv2.imshow("YOLOv8 ONNX Pi5", frame)
    if cv2.waitKey(1) == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
