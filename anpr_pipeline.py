"""
anpr_pipeline.py
----------------
Full ANPR pipeline:
  1. Run YOLOv8 to detect license plate regions.
  2. Crop each detected region.
  3. Pre-process the crop for better OCR accuracy.
  4. Run EasyOCR to extract the plate text.
  5. Post-process / clean the raw OCR output.
  6. Append results to a CSV (and optionally a SQLite DB).

Usage (single image):
    python src/anpr_pipeline.py --source path/to/image.jpg

Usage (folder):
    python src/anpr_pipeline.py --source path/to/folder/

Usage (video):
    python src/anpr_pipeline.py --source path/to/video.mp4 --video

Usage (webcam):
    python src/anpr_pipeline.py --source 0 --video
"""
import os


os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_mkldnn"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import argparse
import csv
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except Exception:
    PADDLEOCR_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except Exception:
    EASYOCR_AVAILABLE = False

if not (PADDLEOCR_AVAILABLE or EASYOCR_AVAILABLE):
    raise ImportError(
        "No OCR backend is available. Install `easyocr` or `paddleocr` in this environment."
    )

# ── Config ─────────────────────────────────────────────────────────────────
DEFAULT_MODEL = "models/best.pt"
CROPS_DIR      = Path("outputs/crops")
RESULTS_CSV    = Path("outputs/results/plates.csv")
RESULTS_DB     = Path("outputs/results/plates.db")
CONF_THRESHOLD = 0.40         # minimum YOLO detection confidence (raised from 0.05 to cut false positives)
IOU_THRESHOLD  = 0.45
OCR_LANGUAGES  = "en"        # change to a string supported by PaddleOCR or EasyOCR, e.g. "en", "ch", "french"
DEFAULT_OCR_BACKEND = "paddle"  # auto, paddle, easyocr
SHOW_PREVIEW   = False         # set True to display annotated frames
MIN_PLATE_LENGTH = 4          # minimum characters in a valid plate
MIN_PLATE_CONF = 0.40         # minimum confidence for the detection box to record a plate (raised from 0.15)
# ───────────────────────────────────────────────────────────────────────────

CROPS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)


# ── Pre-processing helpers ─────────────────────────────────────────────────

def preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """
    Enhance a cropped plate image for better OCR
    """

    h, w = crop.shape[:2]

    if w < 800:
        scale = 800 / w
        crop = cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)

    blur = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    thresh = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    return thresh


def clean_plate_text(raw: str) -> str:
    """
    Normalize raw OCR text into a clean plate string.

    Steps
    -----
    1. Strip everything that isn't A-Z or 0-9.
    2. Apply common OCR character fixes (letter → digit and digit → letter
       where the plate format demands it).
    3. Remove all occurrences of the Indian emblem text "IND" and its OCR
       variants (1ND, 0ND, IN0, INO) regardless of position in the string.

    Why the emblem removal comes last
    ----------------------------------
    The substitution pass converts  I → 1  and  O / 0 → 0  first, so every
    emblem variant collapses to one of:  1ND | 0ND | 1N0 | 0N0 etc.
    A single regex applied after substitution therefore catches all variants
    without needing a separate pre-substitution pass.

    Examples
    --------
    INDTN07AB1234  →  TN07AB1234
    TN07AB1234IND  →  TN07AB1234
    TN07INDAB1234  →  TN07AB1234
    TN071NDAB1234  →  TN07AB1234   (1ND variant)
    TN070NDAB1234  →  TN07AB1234   (0ND variant)
    TN07IN0AB1234  →  TN07AB1234   (IN0 variant)
    """
    # 1. Keep only alphanumeric characters, uppercase
    text = re.sub(r'[^A-Z0-9]', '', raw.upper())

    # 2. Common OCR character substitutions
    text = text.replace("O", "0")
    text = text.replace("I", "1")
    text = text.replace("Z", "2")
    text = text.replace("S", "5")
    text = text.replace("B", "8")
    text = text.replace("$", "5")   # $ → digit 5 (pre-alpha region)
    text = text.replace("5", "S")   # 5 → S  in the letter region

    # 3. Remove Indian emblem "IND" and all OCR variants wherever they appear.
    #    After step 2:  I→1, O/0→0, D stays D
    #    Variants that can appear: 1ND  0ND  1N0  0N0
    #    Pattern: [10]N[D0]  covers every combination.
    text = re.sub(r'[10]N[D0]', '', text)

    return text


def is_valid_indian_plate(text: str) -> bool:
    """
    Validate that cleaned plate text matches a known Indian number plate format.
    Rejects logos, watermarks, and random OCR noise.

    Accepted formats (all after clean_plate_text normalisation):
    ┌─────────────────────────────────────────────────────────┐
    │  Standard   : AA 00 AA 0000   e.g. TN07AB1234           │
    │  Old series : AA 00 A  0000   e.g. TN07A1234            │
    │  BH series  : 00 BH 0000 AA  e.g. 22BH0001AA           │
    │  Temporary  : TEMP + digits   e.g. TEMP001              │
    └─────────────────────────────────────────────────────────┘
    Returns True if text matches any valid pattern, False otherwise.
    """
    if not text:
        return False

    # Standard new format:  2 letters + 2 digits + 1-3 letters + 1-4 digits
    # e.g. TN07AB1234 / TN07A1234 / MH12DE1433
    if re.fullmatch(r'[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{1,4}', text):
        return True

    # BH (Bharat) series: 2 digits + BH + 4 digits + 2 letters
    # e.g. 22BH0001AA
    if re.fullmatch(r'[0-9]{2}8H[0-9]{4}[A-Z]{1,2}', text):   # B→8 after substitution
        return True

    # Temporary / transit plates: TEMP + digits
    if re.fullmatch(r'TEMP[0-9]{1,6}', text):
        return True

    return False


# ── CSV / DB persistence ───────────────────────────────────────────────────

CSV_HEADER = ["timestamp", "source", "frame_id",
              "plate_text", "confidence", "bbox", "crop_path"]


def _ensure_csv():
    if not RESULTS_CSV.exists():
        with open(RESULTS_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)


def _ensure_db():
    con = sqlite3.connect(RESULTS_DB)
    con.execute("""
        CREATE TABLE IF NOT EXISTS plates (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT,
            source      TEXT,
            frame_id    INTEGER,
            plate_text  TEXT,
            confidence  REAL,
            bbox        TEXT,
            crop_path   TEXT
        )
    """)
    con.commit()
    con.close()


def save_result(record: dict):
    """Append one detection record to both the CSV and SQLite DB."""
    _ensure_csv()
    _ensure_db()

    row = [
        record["timestamp"],
        record["source"],
        record["frame_id"],
        record["plate_text"],
        record["confidence"],
        str(record["bbox"]),
        record["crop_path"],
    ]

    # CSV
    with open(RESULTS_CSV, "a", newline="") as f:
        csv.writer(f).writerow(row)

    # SQLite
    con = sqlite3.connect(RESULTS_DB)
    con.execute(
        "INSERT INTO plates (timestamp,source,frame_id,plate_text,"
        "confidence,bbox,crop_path) VALUES (?,?,?,?,?,?,?)",
        row,
    )
    con.commit()
    con.close()

# ── Core pipeline ──────────────────────────────────────────────────────────

class ANPRPipeline:
    def __init__(self, model_path: str, device: str = "cpu", ocr_backend: str = DEFAULT_OCR_BACKEND):
        print(f"Loading YOLOv8 model from: {model_path}")
        self.detector = YOLO(model_path)

        self.device = device
        self.ocr_backend = None
        self.reader = None
        self.ocr_backend_arg = ocr_backend.lower()

        if self.ocr_backend_arg == "paddle":
            self._init_paddleocr()
        elif self.ocr_backend_arg == "easyocr":
            self._init_easyocr()
        else:
            # Prefer PaddleOCR when available; fallback to EasyOCR only if needed.
            if PADDLEOCR_AVAILABLE:
                self._init_paddleocr()
            elif EASYOCR_AVAILABLE:
                self._init_easyocr()
            else:
                raise RuntimeError("No OCR backend available; install easyocr or paddleocr.")

    def _init_paddleocr(self):
        if not PADDLEOCR_AVAILABLE:
            raise RuntimeError("PaddleOCR is not installed in this environment.")
        print("Initializing PaddleOCR...")
        try:
            self.reader = PaddleOCR(use_angle_cls=False,
                                     lang=OCR_LANGUAGES,
                                     enable_mkldnn=False)
            self.ocr_backend = "paddle"
        except Exception as exc:
            if self.ocr_backend_arg == "paddle":
                raise
            if EASYOCR_AVAILABLE:
                print("[warn] PaddleOCR failed to initialize, falling back to EasyOCR:", exc)
                self._init_easyocr()
            else:
                raise

    def _init_easyocr(self):
        if not EASYOCR_AVAILABLE:
            raise RuntimeError("EasyOCR is not installed in this environment.")
        print("Initializing EasyOCR...")
        languages = [lang.strip() for lang in OCR_LANGUAGES.split(",") if lang.strip()]
        self.reader = easyocr.Reader(languages, gpu=False)
        self.ocr_backend = "easyocr"

    def _switch_to_easyocr(self):
        if self.ocr_backend == "easyocr":
            return
        if not EASYOCR_AVAILABLE:
            raise RuntimeError("PaddleOCR failed and EasyOCR is not installed.")
        print("[warn] Switching OCR backend to EasyOCR.")
        self._init_easyocr()

    # ── Single frame ──────────────────────────────────────────────────────

    def process_frame(self,
                      frame: np.ndarray,
                      source_name: str,
                      frame_id: int = 0) -> list[dict]:
        """
        Run detection + OCR on one BGR frame.
        Returns a list of result dicts (one per detected plate).
        """
        results = self.detector.predict(
        frame,
        conf    = CONF_THRESHOLD,
        iou     = IOU_THRESHOLD,
        device  = self.device,
        verbose = True,
)

        detections = []
        seen_plates = set()
        h, w = frame.shape[:2]

        for r in results:
            for i, box in enumerate(r.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf            = float(box.conf[0])

                # Clamp to frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                # ── Crop ──────────────────────────────────────────────
                pad = 15
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)

                crop = frame[y1:y2, x1:x2]
                processed = preprocess_crop(crop)

                if len(processed.shape) == 2:
                    processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

                # ── Save crop ─────────────────────────────────────────
                ts_str    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                crop_name = f"{ts_str}_f{frame_id}_d{i}.jpg"
                crop_path = str(CROPS_DIR / crop_name)
                cv2.imwrite(crop_path, crop)

                # OCR
                ocr_lines = []
                if self.ocr_backend == "paddle":
                    result = None
                    try:
                        result = self.reader.ocr(processed, cls=False)
                        if not result or result[0] is None:
                            result = self.reader.ocr(crop, cls=False)
                    except Exception as exc:
                        print(f"[warn] PaddleOCR runtime failed on frame {frame_id}, detection {i}: {exc}")
                        result = []
                        if self.ocr_backend_arg != "paddle" and EASYOCR_AVAILABLE:
                            print("[warn] Switching to EasyOCR due to PaddleOCR failure.")
                            self._switch_to_easyocr()
                            result = self.reader.readtext(processed, detail=1, paragraph=False)
                            if not result:
                                result = self.reader.readtext(crop, detail=1, paragraph=False)

                    if result:
                        for line in result:
                            if not isinstance(line, (list, tuple)) or len(line) < 2:
                                continue

                            box = line[0]          # bounding box
                            text = line[1][0] if isinstance(line[1], (list, tuple)) else str(line[1])
                            y = 0
                            if isinstance(box, (list, tuple)) and box and isinstance(box[0], (list, tuple)):
                                y = float(box[0][1])
                            ocr_lines.append((y, text))

                else:
                    result = self.reader.readtext(processed, detail=1, paragraph=False)
                    if not result:
                        result = self.reader.readtext(crop, detail=1, paragraph=False)

                    ocr_lines = []
                    for line in result:
                        box = line[0]          # bounding box
                        text = line[1]         # OCR text
                        y = box[0][1]          # top y coordinate
                        ocr_lines.append((y, text))

                # top-to-bottom order
                ocr_lines.sort(key=lambda x: x[0])
                raw_text = "\n".join([text for _, text in ocr_lines])

                # clean_plate_text handles ALL normalisation + IND removal in one place
                plate_text = clean_plate_text(raw_text.replace("\n", ""))

                # Skip UNKNOWN detections
                if raw_text.strip().upper() == "UNKNOWN":
                    continue

                # Skip if plate is too short or confidence too low
                if len(plate_text) < MIN_PLATE_LENGTH or conf < MIN_PLATE_CONF:
                    continue

                # Skip if text does not match any valid Indian plate format
                # This blocks logos, watermarks, and random OCR noise
                if not is_valid_indian_plate(plate_text):
                    print(f"  [skip] '{plate_text}' rejected — not a valid plate format (conf={conf:.2f})")
                    continue

                # ── Build record ──────────────────────────────────────
                record = {
                    "timestamp" : datetime.now().isoformat(),
                    "source"    : source_name,
                    "frame_id"  : frame_id,
                    "plate_text": plate_text,
                    "confidence": round(conf, 4),
                    "bbox"      : (x1, y1, x2, y2),
                    "crop_path" : crop_path,
                }
                save_result(record)
                detections.append(record)

                # ── Draw on frame ─────────────────────────────────────
                color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                display_text = plate_text if plate_text else (raw_text.strip() or "UNKNOWN")
                label = f"{display_text}  {conf:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                text_x = x1
                text_y = max(y1 - 8, text_h + 8)
                cv2.rectangle(
                    frame,
                    (text_x, text_y - text_h - 8),
                    (text_x + text_w + 10, text_y),
                    color,
                    cv2.FILLED,
                )
                cv2.putText(
                    frame,
                    label,
                    (text_x + 5, text_y - 5),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                    cv2.LINE_AA,
                )

        return detections, frame

    # ── Image mode ────────────────────────────────────────────────────────

    def run_images(self, source: Path):
        """Process a single image or a directory of images. Returns list of detected plates."""
        if source.is_dir():
            paths = sorted(source.glob("*"))
            paths = [p for p in paths
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        else:
            paths = [source]

        all_plates = []
        total_plates = 0
        for idx, img_path in enumerate(paths):
            frame = cv2.imread(str(img_path))
            if frame is None:
                print(f"  [warn] Cannot read {img_path}")
                continue

            detections, annotated = self.process_frame(
                frame, source_name=img_path.name, frame_id=idx)

            total_plates += len(detections)
            for d in detections:
                plate = d['plate_text']
                all_plates.append(plate)
                print(f"  {plate} (conf={d['confidence']:.2f})")

            if SHOW_PREVIEW:
                cv2.imshow("ANPR", annotated)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    break

        print(f"\nProcessed {len(paths)} images, detected {total_plates} plates.")
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

        return all_plates

    # ── Video / webcam mode ───────────────────────────────────────────────

    def run_video(self, source, output_path: str = "outputs/output_detected.mp4"):
        """
        Process a video file or a webcam index.
        Returns list of detected plates.
        """
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        source_name = str(source) if isinstance(source, (str, Path)) else f"webcam_{source}"
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Try multiple codecs for better compatibility
        codecs = ["XVID", "MJPG", "mp4v", "WMV1"]
        writer = None
        used_codec = None

        for codec_name in codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            test_writer = cv2.VideoWriter(
                str(output_file),
                fourcc,
                fps,
                (frame_width, frame_height)
            )
            if test_writer.isOpened():
                writer = test_writer
                used_codec = codec_name
                break
            test_writer.release()

        if not writer or not writer.isOpened():
            raise RuntimeError(f"Cannot initialize video writer. Tried codecs: {codecs}. Ensure OpenCV has video codec support.")

        frame_id = 0
        all_plates = []
        total_plates = 0

        print(f"Processing video...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                break

            try:
                detections, annotated = self.process_frame(
                    frame, source_name=source_name, frame_id=frame_id)
            except Exception as exc:
                print(f"[warn] Frame {frame_id} processing error: {exc}")
                frame_id += 1
                continue

            total_plates += len(detections)
            for d in detections:
                plate = d['plate_text']
                all_plates.append(plate)
                print(f"  {plate} (conf={d['confidence']:.2f})")

            writer.write(annotated)
            cv2.imshow("ANPR", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Exiting video processing early via 'q'.")
                break

            frame_id += 1

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        print(f"\nProcessed {frame_id} frames, detected {total_plates} plates.")

        return all_plates


# ── CLI entry point ────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="ANPR pipeline: detect + OCR + save")
    p.add_argument("--source", default=None,
               help="Image path / folder / video file / webcam index")
    p.add_argument("--model",  default=DEFAULT_MODEL,
                   help="Path to trained YOLOv8 .pt weights")
    p.add_argument("--device", default="cpu",
                   help="'cpu', '0', '1', etc.")
    p.add_argument("--ocr-backend", default=DEFAULT_OCR_BACKEND,
                   choices=["auto", "paddle", "easyocr"],
                   help="OCR backend to use (default: paddle)")
    p.add_argument("--video",  action="store_true",
                   help="Treat source as a video / webcam")
    p.add_argument("--show",   action="store_true",
                   help="Display annotated frames in a window")
    p.add_argument("--output", default="outputs/output_detected.mp4",
                   help="Path to save the annotated output video")
    return p.parse_args()


def main():
    args = parse_args()
    global SHOW_PREVIEW
    SHOW_PREVIEW = args.show

    pipeline = ANPRPipeline(
        model_path=args.model,
        device=args.device,
        ocr_backend=args.ocr_backend,
    )

    source = args.source
    if not source:
        source = input("Enter image/video path: ")

    all_plates = []
    if args.video:
        try:
            source = int(source)
        except ValueError:
            source = Path(source)
        all_plates = pipeline.run_video(source, output_path=args.output)
    else:
        all_plates = pipeline.run_images(Path(source))

    # Display summary of detected plates
    if all_plates:
        unique_plates = list(dict.fromkeys(all_plates))  # Remove duplicates while preserving order
        print("\n" + "="*24)
        print("VIDEO DETECTION COMPLETE")
        print("="*24)
        for plate in unique_plates:
            print(f"FINAL PLATE: {plate}")
    else:
        print("\nNo plates detected.")

    print(f"\nResults saved:")
    print(f"  CSV: {RESULTS_CSV.resolve()}")
    print(f"  DB:  {RESULTS_DB.resolve()}")
    print(f"  Crops: {CROPS_DIR.resolve()}")


if __name__ == "__main__":
    main()