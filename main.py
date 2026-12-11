import base64
import logging
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pillow_heif import register_heif_opener
from ultralytics import YOLO


register_heif_opener()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_FILES = {"demo_crowd_1.jpg", "demo_crowd_2.jpg"}
model = None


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = YOLO("yolov8s.pt")
    logger.info("Model YOLO dimuat: yolov8s.pt")
    yield
    model = None


app = FastAPI(title="YOLOv8 People Counter", lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/samples/{filename}")
async def sample_image(filename: str):
    if filename not in SAMPLE_FILES:
        raise HTTPException(status_code=404, detail="Sampel tidak ditemukan.")
    sample_path = BASE_DIR / "samples" / filename
    if not sample_path.is_file():
        raise HTTPException(status_code=404, detail="Sampel tidak ditemukan.")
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
        result = model.predict(
            image,
            conf=conf,
            imgsz=imgsz,
            classes=[0],
            verbose=False,
        )[0]
        inference_ms = round((time.perf_counter() - inference_started) * 1000, 1)
        detections = []

        if result.boxes is not None:
            boxes = result.boxes
            coordinates = boxes.xyxy.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()

            for bbox, confidence in zip(coordinates, confidences):
                detections.append({
                    "label": "Person",
                    "confidence": float(confidence),
                    "bbox": [float(value) for value in bbox],
                })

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
            "model_name": "YOLOv8s",
        }
    except Exception as exc:
        logger.exception("Inferensi gagal")
        raise HTTPException(status_code=500, detail="Inferensi model gagal.") from exc
