import base64
import logging
import math
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

try:
    from pillow_heif import register_heif_opener
except ImportError:
    register_heif_opener = None


if register_heif_opener is not None:
    register_heif_opener()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8s.onnx"
SAMPLE_FILES = {"demo_crowd_1.jpg", "demo_crowd_2.jpg"}
model: ort.InferenceSession | None = None


def load_any_image(image_bytes: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            source.load()
            return source.convert("RGB")
    except Exception as exc:
        logger.debug("Pillow could not decode uploaded image: %s", exc)

    try:
        decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is not None:
            rgb_image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb_image)
    except (cv2.error, ValueError) as exc:
        logger.debug("OpenCV could not decode uploaded image: %s", exc)

    raise HTTPException(
        status_code=400,
        detail="Format file tidak dapat dibaca sebagai gambar.",
    )


def input_size(session: ort.InferenceSession, requested_size: int) -> tuple[int, int]:
    shape = session.get_inputs()[0].shape
    fixed_height = shape[-2] if isinstance(shape[-2], int) else None
    fixed_width = shape[-1] if isinstance(shape[-1], int) else None
    if fixed_height and fixed_width:
        return fixed_width, fixed_height

    size = max(32, math.ceil(requested_size / 32) * 32)
    return size, size


def preprocess_image(
    image: Image.Image, target_width: int, target_height: int
) -> tuple[np.ndarray, float, int, int]:
    rgb_image = np.asarray(image, dtype=np.uint8)
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    height, width = bgr_image.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(
        bgr_image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )

    horizontal_padding = target_width - resized_width
    vertical_padding = target_height - resized_height
    left = horizontal_padding // 2
    right = horizontal_padding - left
    top = vertical_padding // 2
    bottom = vertical_padding - top
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    rgb_padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb_padded.transpose(2, 0, 1), dtype=np.float32)
    tensor = np.expand_dims(tensor / 255.0, axis=0)
    return tensor, scale, left, top


def parse_detections(
    output: np.ndarray,
    image_width: int,
    image_height: int,
    scale: float,
    pad_left: int,
    pad_top: int,
    confidence_threshold: float,
) -> list[dict[str, object]]:
    predictions = np.asarray(output)
    if predictions.ndim == 3 and predictions.shape[0] == 1:
        predictions = predictions[0]
    if predictions.ndim != 2:
        raise ValueError(f"Unexpected YOLO output shape: {predictions.shape}")
    if predictions.shape[0] == 84:
        predictions = predictions.T
    elif predictions.shape[1] != 84:
        raise ValueError(f"Unexpected YOLO output shape: {predictions.shape}")

    if predictions.shape[1] < 5:
        raise ValueError(f"Unexpected YOLO output shape: {predictions.shape}")

    scores = predictions[:, 4]
    valid = np.isfinite(scores) & (scores >= confidence_threshold)
    valid &= np.all(np.isfinite(predictions[:, :4]), axis=1)
    if not np.any(valid):
        return []

    person_predictions = predictions[valid]
    scores = person_predictions[:, 4]
    centers_x = person_predictions[:, 0]
    centers_y = person_predictions[:, 1]
    widths = person_predictions[:, 2]
    heights = person_predictions[:, 3]
    boxes = np.column_stack(
        (
            centers_x - widths / 2,
            centers_y - heights / 2,
            widths,
            heights,
        )
    )
    kept_indices = cv2.dnn.NMSBoxes(
        boxes.tolist(),
        scores.astype(float).tolist(),
        float(confidence_threshold),
        0.45,
    )
    if len(kept_indices) == 0:
        return []

    detections = []
    for index in np.asarray(kept_indices).reshape(-1):
        x, y, width, height = boxes[int(index)]
        x1 = float(np.clip((x - pad_left) / scale, 0, image_width))
        y1 = float(np.clip((y - pad_top) / scale, 0, image_height))
        x2 = float(np.clip((x + width - pad_left) / scale, 0, image_width))
        y2 = float(np.clip((y + height - pad_top) / scale, 0, image_height))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            {
                "label": "Person",
                "confidence": float(scores[int(index)]),
                "bbox": [x1, y1, x2, y2],
            }
        )
    return detections


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model ONNX tidak ditemukan: {MODEL_PATH}")
    model = ort.InferenceSession(
        str(MODEL_PATH), providers=["CPUExecutionProvider"]
    )
    logger.info("Model dimuat: %s", MODEL_PATH.name)
    yield
    model = None


app = FastAPI(title="YOLOv8 People Counter", lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/samples/{filename}")
async def sample_image(filename: str):
    if filename not in SAMPLE_FILES:
        raise HTTPException(status_code=404, detail=f"Sampel tidak ditemukan: {filename}")
    sample_path = BASE_DIR / "samples" / filename
    if not sample_path.is_file():
        raise HTTPException(status_code=404, detail=f"File sampel tidak ditemukan: {filename}")
    return FileResponse(sample_path, media_type="image/jpeg")


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = Form(0.35, ge=0.0, le=1.0),
    imgsz: int = Form(1280, ge=320, le=2048),
    return_image: bool = Form(False),
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum siap.")

    try:
        contents = await file.read()
        image = load_any_image(contents)
    finally:
        await file.close()

    try:
        inference_started = time.perf_counter()
        target_width, target_height = input_size(model, imgsz)
        tensor, scale, pad_left, pad_top = preprocess_image(
            image, target_width, target_height
        )
        input_name = model.get_inputs()[0].name
        output = model.run(None, {input_name: tensor})[0]
        detections = parse_detections(
            output,
            image.width,
            image.height,
            scale,
            pad_left,
            pad_top,
            conf,
        )
        inference_ms = round((time.perf_counter() - inference_started) * 1000, 1)

        image_base64 = ""
        if return_image:
            jpeg_buffer = BytesIO()
            image.save(jpeg_buffer, format="JPEG", quality=90)
            image_base64 = "data:image/jpeg;base64," + base64.b64encode(
                jpeg_buffer.getvalue()
            ).decode("ascii")
        return {
            "detections": detections,
            "total_people": len(detections),
            "image_base64": image_base64,
            "inference_ms": inference_ms,
            "model_name": "YOLOv8s (ONNX)",
        }
    except Exception as exc:
        logger.exception("Inferensi gagal")
        raise HTTPException(status_code=500, detail="Inferensi model gagal.") from exc
