import os
import yaml
import re
import cv2
import numpy as np
import time
import logging
import json
import threading
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Depends
from pydantic import BaseModel
from ultralytics import YOLO
from paddleocr import PaddleOCR
from src.normalizer import TextNormalizer
import psycopg2
from psycopg2 import pool as pg_pool
from dotenv import load_dotenv

load_dotenv()

# Structured Logging Setup
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "time": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage()
        }
        if hasattr(record, "extra_info"):
            log_record.update(record.extra_info)
        return json.dumps(log_record)

logger = logging.getLogger("anpr_api")
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setFormatter(JSONFormatter())
logger.addHandler(ch)

app = FastAPI(title="ANPR API")

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
API_KEY = os.getenv("ANPR_API_KEY", "")
USE_MOCK_DB = os.getenv("USE_MOCK_DB", "false").lower() == "true"  # fail closed: real DB unless explicitly mocked

# Load Configuration (relative to the repo, not the shell's working directory)
with open(ROOT / "config" / "prod_v1.yaml", "r") as f:
    config = yaml.safe_load(f)
if not os.path.isabs(config["pipeline"]["detector"]["model_path"]):
    config["pipeline"]["detector"]["model_path"] = str(ROOT / config["pipeline"]["detector"]["model_path"])
if USE_MOCK_DB:
    logger.warning("USE_MOCK_DB=true: vehicle statuses are FAKE (prefix-based). Never use this at a real gate.")

logger.info("Initializing models...", extra={"extra_info": {"engine": config["pipeline"]["ocr"]["engine"]}})
det_model = YOLO(config["pipeline"]["detector"]["model_path"])
ocr_cfg = config["pipeline"]["ocr"]
ocr_model = PaddleOCR(
    lang=ocr_cfg["lang"],
    use_doc_orientation_classify=ocr_cfg["use_doc_orientation_classify"],
    use_doc_unwarping=ocr_cfg["use_doc_unwarping"],
    use_textline_orientation=ocr_cfg["use_textline_orientation"],
    engine=ocr_cfg["engine"],
    device=ocr_cfg["device"]
)
norm = TextNormalizer()
plate_regex = re.compile(ocr_cfg["regex_validation"])
# YOLO and PaddleOCR objects aren't guaranteed thread-safe; serialize inference across worker threads.
infer_lock = threading.Lock()
_db_pool = None

def get_db_pool():
    global _db_pool
    if _db_pool is None:
        _db_pool = pg_pool.SimpleConnectionPool(
            1, int(os.getenv("DB_POOL_MAX", "5")),
            host=os.getenv("DB_HOST", "localhost"), port=os.getenv("DB_PORT", "5432"),
            user=os.getenv("DB_USER", "postgres"), password=os.getenv("DB_PASSWORD", ""),
            dbname=os.getenv("DB_NAME", "anpr_db"), connect_timeout=3,
        )
    return _db_pool

def require_api_key(x_api_key: str = Header(default="")):
    """If ANPR_API_KEY is set, every scan must send it as X-API-Key."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

def ordered_text(res) -> str:
    """Join OCR lines top-to-bottom, left-to-right (two-row plates: 'MH12' over 'AB1234')."""
    texts = res.get("rec_texts", []) or []
    polys = res.get("rec_polys") or res.get("dt_polys")
    try:
        if polys is not None and len(polys) == len(texts):
            keyed = []
            for t, p in zip(texts, polys):
                ys = [pt[1] for pt in p]; xs = [pt[0] for pt in p]
                keyed.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), t))
            h = max(k[2] for k in keyed) or 1
            keyed.sort(key=lambda k: (round(k[0] / (h * 0.6)), k[1]))  # same row if centers are close
            return "".join(k[3] for k in keyed)
    except Exception:
        pass
    return "".join(texts)

def query_vehicle_status(plate_text: str) -> str:
    """PostgreSQL lookup for the vehicle status."""
    if USE_MOCK_DB:
        if plate_text.startswith("MH"): return "STUDENT"
        if plate_text.startswith("DL"): return "STAFF"
        if plate_text.startswith("KA"): return "VISITOR"
        return "UNKNOWN"
        
    conn = None
    try:
        p = get_db_pool()
        conn = p.getconn()
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM vehicles WHERE plate = %s", (plate_text,))
            res = cur.fetchone()
        return res[0] if res else "UNKNOWN"
    except Exception as e:
        logger.error(f"DB Error: {e}")
        return "MANUAL_VERIFICATION"  # can't confirm the vehicle: a guard must check, never auto-classify
    finally:
        if conn is not None:
            try:
                get_db_pool().putconn(conn)
            except Exception:
                pass

@app.get("/health")
def health():
    return {"status": "ok", "mock_db": USE_MOCK_DB, "auth": bool(API_KEY)}

@app.post("/api/anpr/scan", dependencies=[Depends(require_api_key)])
def scan_plate(image: UploadFile = File(...)):
    # Sync handler: FastAPI runs it in a worker thread so heavy inference doesn't freeze the event loop.
    start_time = time.time()

    img_bytes = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(img_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if img is None:
        logger.error("Invalid image received.")
        raise HTTPException(status_code=400, detail="Invalid or unsupported image")
        
    h, w = img.shape[:2]
    
    # 1. Detect Plate
    det_conf_min = config["pipeline"]["detector"].get("confidence_threshold", 0.25)
    with infer_lock:
        det_res = det_model.predict(img, verbose=False, conf=det_conf_min)
    if not det_res or len(det_res[0].boxes) == 0:
        latency = round(time.time() - start_time, 3)
        res = {
            "plate": "",
            "detector_confidence": 0.0,
            "ocr_confidence": 0.0,
            "final_confidence": 0.0,
            "status": "MANUAL_VERIFICATION",
            "message": "No plate detected",
            "latency_s": latency
        }
        logger.info("Scan completed (No Plate)", extra={"extra_info": res})
        return res
        
    boxes = det_res[0].boxes
    best_idx = boxes.conf.argmax().item()
    det_conf = float(boxes.conf[best_idx].item())
    x1, y1, x2, y2 = map(int, boxes.xyxy[best_idx].tolist())
    
    # 2. Crop with padding
    pad = config["pipeline"]["crop"]["padding_px"]
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = img[py1:py2, px1:px2]
    
    # 3. OCR
    with infer_lock:
        res_ocr = list(ocr_model.predict(crop))
    raw_text = ""
    ocr_conf = 0.0
    if res_ocr and res_ocr[0] and 'rec_texts' in res_ocr[0] and len(res_ocr[0]['rec_texts']) > 0:
        raw_text = ordered_text(res_ocr[0])
        scores = res_ocr[0]['rec_scores']
        ocr_conf = sum(scores) / len(scores) if scores else 0.0
        
    # 4. Normalize
    plate_text = norm.normalize(raw_text)
    
    # 5. Validation and Confidence
    final_conf = det_conf * ocr_conf
    is_valid = bool(plate_regex.match(plate_text)) or norm.is_valid(plate_text)  # includes BH series
    
    # 6. Status Determination
    status = "MANUAL_VERIFICATION"
    if is_valid and final_conf >= config["pipeline"]["ocr"]["confidence_threshold"]:
        status = query_vehicle_status(plate_text)
        
    latency = round(time.time() - start_time, 3)
    response = {
        "plate": plate_text,
        "detector_confidence": round(det_conf, 4),
        "ocr_confidence": round(ocr_conf, 4),
        "final_confidence": round(final_conf, 4),
        "status": status,
        "is_format_valid": is_valid,
        "latency_s": latency
    }
    
    logger.info(f"Scan completed: {status}", extra={"extra_info": response})
    return response

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
