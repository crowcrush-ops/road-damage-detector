from pathlib import Path
import cv2

CLASS_NAMES = {"D00": "Longitudinal crack", "D10": "Transverse crack", "D20": "Alligator crack", "D40": "Pothole"}
# 640px matches the checkpoint's training configuration and keeps CPU inference
# within the memory available on Render's free web-service plan.
INFERENCE_IMAGE_SIZE = 640

def damage_code(label):
    """Accept standard RDD codes and common trained-model labels such as D00-LongitudinalCrack."""
    normalised = str(label).upper().replace("_", "-")
    return next((code for code in CLASS_NAMES if normalised == code or normalised.startswith(f"{code}-")), None)
class ModelNotConfigured(Exception): pass

class RoadDamageDetector:
    def __init__(self, weights_path, threshold):
        self.weights_path, self.threshold, self.model, self.load_error = Path(weights_path), threshold, None, None
        self._load()
    def _load(self):
        if not self.weights_path.is_file():
            self.load_error = f"Model not configured. Place compatible road-damage YOLO weights at {self.weights_path.name} and restart the API."
            return
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights_path))
            names = [str(v) for v in self.model.names.values()]
            if not any(damage_code(name) for name in names):
                self.model = None; self.load_error = "Configured weights do not expose supported road-damage classes (D00, D10, D20, D40)."
        except Exception as exc: self.load_error = f"Unable to load model: {exc}"
    def status(self): return {"configured": self.model is not None, "weights_file": self.weights_path.name, "message": self.load_error or "Road-damage model loaded."}
    def detect(self, image_path, threshold):
        if not self.model: raise ModelNotConfigured(self.load_error)
        output = self.model.predict(source=str(image_path), conf=threshold, imgsz=INFERENCE_IMAGE_SIZE, verbose=False)[0]
        answer = []
        for box in output.boxes:
            code = damage_code(self.model.names[int(box.cls[0])])
            if not code: continue
            x1,y1,x2,y2 = [int(v) for v in box.xyxy[0].tolist()]
            answer.append({"category": CLASS_NAMES[code], "confidence": round(float(box.conf[0]), 4), "x1":x1,"y1":y1,"x2":x2,"y2":y2})
        return answer
    def annotate(self, source, detections, destination):
        image = cv2.imread(str(source))
        yellow, black, white = (0, 220, 255), (18, 18, 18), (255, 255, 255)
        potholes = sum(d["category"] == "Pothole" for d in detections)
        cracks = len(detections) - potholes
        for d in detections:
            label = "Pothole" if d["category"] == "Pothole" else "Crack"
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            cv2.rectangle(image, (x1, y1), (x2, y2), yellow, 3)
            (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .7, 2)
            label_top = max(0, y1 - label_height - baseline - 10)
            cv2.rectangle(image, (x1, label_top), (x1 + label_width + 14, y1), yellow, -1)
            cv2.putText(image, label, (x1 + 7, y1 - baseline - 5), cv2.FONT_HERSHEY_SIMPLEX, .7, black, 2, cv2.LINE_AA)
        if detections:
            lines = [f"Pothole: {potholes}", f"Crack: {cracks}"]
            x, y = max(14, image.shape[1] - 235), max(38, image.shape[0] - 55)
            cv2.rectangle(image, (x - 10, y - 34), (image.shape[1] - 12, image.shape[0] - 12), black, -1)
            for index, text in enumerate(lines):
                cv2.putText(image, text, (x, y + index * 34), cv2.FONT_HERSHEY_SIMPLEX, .8, white, 2, cv2.LINE_AA)
        cv2.imwrite(str(destination), image)
