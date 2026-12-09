import ast
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


INFERENCE_IMAGE_SIZE = 384
NMS_IOU_THRESHOLD = 0.5

CLASS_NAMES = {
    "D00": "Longitudinal crack",
    "D10": "Transverse crack",
    "D20": "Alligator crack",
    "D40": "Pothole",
}


class ModelNotConfigured(RuntimeError):
    pass


def damage_code(label: str) -> str | None:
    normalized = label.strip().lower()
    if normalized.startswith("d00") or "longitudinal" in normalized:
        return "D00"
    if normalized.startswith("d10") or "transverse" in normalized:
        return "D10"
    if normalized.startswith("d20") or "alligator" in normalized:
        return "D20"
    if normalized.startswith("d40") or "pothole" in normalized:
        return "D40"
    return None


def letterbox(
    image: np.ndarray,
    image_size: int = INFERENCE_IMAGE_SIZE,
) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    scale = min(image_size / height, image_size / width)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )

    pad_width = int(np.mod(image_size - resized_width, 32))
    pad_height = int(np.mod(image_size - resized_height, 32))
    left = int(round(pad_width / 2 - 0.1))
    right = int(round(pad_width / 2 + 0.1))
    top = int(round(pad_height / 2 - 0.1))
    bottom = int(round(pad_height / 2 + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, left, top


def decode_predictions(
    output: np.ndarray,
    class_codes: dict[int, str],
    class_count: int,
    threshold: float,
    image_shape: tuple[int, int],
    scale: float,
    pad_left: int,
    pad_top: int,
) -> list[dict[str, int | float | str]]:
    if output.ndim != 3 or output.shape[0] != 1:
        raise RuntimeError(f"Unexpected ONNX output shape: {output.shape}")

    predictions = output[0]
    feature_count = 4 + class_count
    if predictions.shape[0] == feature_count:
        predictions = predictions.T
    elif predictions.shape[1] != feature_count:
        raise RuntimeError(f"Unexpected ONNX prediction shape: {output.shape}")

    if predictions.shape[0] == 0:
        return []

    scores = predictions[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)
    image_height, image_width = image_shape
    detections: list[dict[str, int | float | str]] = []

    for class_id, code in class_codes.items():
        candidate_indices = np.flatnonzero(
            (class_ids == class_id) & (confidences >= threshold)
        )
        if candidate_indices.size == 0:
            continue

        boxes: list[list[float]] = []
        box_confidences: list[float] = []
        for candidate_index in candidate_indices:
            center_x, center_y, box_width, box_height = predictions[candidate_index, :4]
            if box_width <= 0 or box_height <= 0:
                continue
            boxes.append(
                [
                    float(center_x - box_width / 2),
                    float(center_y - box_height / 2),
                    float(box_width),
                    float(box_height),
                ]
            )
            box_confidences.append(float(confidences[candidate_index]))

        if not boxes:
            continue

        kept_indices = cv2.dnn.NMSBoxes(
            boxes,
            box_confidences,
            threshold,
            NMS_IOU_THRESHOLD,
        )
        for kept_index in np.asarray(kept_indices).reshape(-1):
            x, y, box_width, box_height = boxes[int(kept_index)]
            x1 = int(max(0, min(image_width, (x - pad_left) / scale)))
            y1 = int(max(0, min(image_height, (y - pad_top) / scale)))
            x2 = int(max(0, min(image_width, (x + box_width - pad_left) / scale)))
            y2 = int(max(0, min(image_height, (y + box_height - pad_top) / scale)))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append({
                "category": CLASS_NAMES[code],
                "confidence": round(box_confidences[int(kept_index)], 4),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            })

    detections.sort(key=lambda item: float(item["confidence"]), reverse=True)
    return detections


class RoadDamageDetector:
    def __init__(self, weights_path: str | Path, threshold: float = 0.01):
        requested_path = Path(weights_path)
        self.weights_path = (
            requested_path
            if requested_path.suffix.lower() == ".onnx"
            else requested_path.with_suffix(".onnx")
        )
        self.model: ort.InferenceSession | None = None
        self.threshold = threshold
        self.input_name = ""
        self.class_codes: dict[int, str] = {}
        self.class_count = 0
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.weights_path.is_file():
            self.load_error = f"ONNX model not found at {self.weights_path}"
            return

        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(
                str(self.weights_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError("The ONNX model must have one input and one output")
            if len(inputs[0].shape) != 4 or inputs[0].shape[1] != 3:
                raise ValueError("The ONNX model must accept NCHW RGB images")

            names_value = session.get_modelmeta().custom_metadata_map.get("names")
            if not names_value:
                raise ValueError("The ONNX model is missing its class-name metadata")
            model_names = ast.literal_eval(names_value)
            if isinstance(model_names, list):
                indexed_names = dict(enumerate(model_names))
            elif isinstance(model_names, dict):
                indexed_names = {int(index): name for index, name in model_names.items()}
            else:
                raise ValueError("The ONNX class-name metadata has an unsupported format")

            if set(indexed_names) != set(range(len(indexed_names))):
                raise ValueError("The ONNX class IDs must be contiguous and start at zero")

            class_codes = {
                index: code
                for index, name in indexed_names.items()
                if (code := damage_code(str(name))) is not None
            }
            if not class_codes:
                raise ValueError("The ONNX model contains no supported road-damage classes")

            self.model = session
            self.input_name = inputs[0].name
            self.class_codes = class_codes
            self.class_count = len(indexed_names)
        except Exception as exc:
            self.load_error = str(exc)
            self.model = None

    def status(self) -> dict[str, str | bool | None]:
        return {
            "configured": self.model is not None,
            "weights_file": self.weights_path.name,
            "message": self.load_error or "Road-damage model loaded.",
        }

    def detect(
        self,
        image_path: str | Path,
        confidence_threshold: float,
    ) -> list[dict[str, int | float | str]]:
        if self.model is None:
            raise ModelNotConfigured(self.load_error or "ONNX model is not configured")
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1")

        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Could not read uploaded image: {image_path}")

        padded, scale, pad_left, pad_top = letterbox(image)
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1 / 255.0,
            size=(padded.shape[1], padded.shape[0]),
            swapRB=True,
        )
        output = self.model.run(None, {self.input_name: blob})[0]
        return decode_predictions(
            output,
            self.class_codes,
            self.class_count,
            confidence_threshold,
            image.shape[:2],
            scale,
            pad_left,
            pad_top,
        )

    def annotate(
        self,
        source: str | Path,
        detections: list[dict[str, int | float | str]],
        destination: str | Path,
    ) -> None:
        image = cv2.imread(str(source))
        if image is None:
            raise OSError(f"Could not read uploaded image: {source}")

        yellow, black, white = (0, 220, 255), (18, 18, 18), (255, 255, 255)
        potholes = sum(detection["category"] == "Pothole" for detection in detections)
        cracks = len(detections) - potholes
        for detection in detections:
            label = "Pothole" if detection["category"] == "Pothole" else "Crack"
            x1, y1, x2, y2 = (
                int(detection[key]) for key in ("x1", "y1", "x2", "y2")
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), yellow, 3)
            (label_width, label_height), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                2,
            )
            label_top = max(0, y1 - label_height - baseline - 10)
            cv2.rectangle(image, (x1, label_top), (x1 + label_width + 14, y1), yellow, -1)
            cv2.putText(
                image,
                label,
                (x1 + 7, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                black,
                2,
                cv2.LINE_AA,
            )
        if detections:
            lines = [f"Pothole: {potholes}", f"Crack: {cracks}"]
            x, y = max(14, image.shape[1] - 235), max(38, image.shape[0] - 55)
            cv2.rectangle(image, (x - 10, y - 34), (image.shape[1] - 12, image.shape[0] - 12), black, -1)
            for index, text in enumerate(lines):
                cv2.putText(
                    image,
                    text,
                    (x, y + index * 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    white,
                    2,
                    cv2.LINE_AA,
                )
        if not cv2.imwrite(str(destination), image):
            raise OSError(f"Could not write annotated image: {destination}")
