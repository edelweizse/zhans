import os
import sys
import cv2
import time
import queue
import threading
import logging
import warnings
import numpy as np
from pathlib import Path
from tqdm import tqdm
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model


# -----------------------------
# Configuration
# -----------------------------
QUEUE_SIZE = 64
DET_SIZE = (640, 640)
SIMILARITY_THRESHOLD = 0.45
DET_THRESH = 0.35
MIN_FACE_SIZE = 12
IOU_DEDUP = 0.45
TRACKING_INTERVAL = 3
TRACK_MARGIN = 0.35
BLUR_MIN_SIZE = 28
BLUR_DET_SCORE = 0.55
TILE_OVERLAP = 0.30
SMALL_FACE_GRID = 2

ROOT = Path(__file__).resolve().parent

INPUT_VIDEO = ROOT / "inputs" / "123.mp4"
OUTPUT_VIDEO = ROOT / "outputs" / "output_protected3.mp4"
SOURCE_FACE_PATH = ROOT / "inputs" / "unn.jpg"
PROTECTED_DIR = ROOT / "inputs" / "protected"

INSWAPPER_PATH = ROOT / "weights" / "inswapper_128.onnx"
INSIGHTFACE_HOME = ROOT / "weights" / "insightface"  # persistent cache location (mounted volume)


# -----------------------------
# Logging / Warnings
# -----------------------------
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("faceswap")


# -----------------------------
# Helpers
# -----------------------------
def ensure_paths():
    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(f"Input video not found: {INPUT_VIDEO}")
    if not SOURCE_FACE_PATH.exists():
        raise FileNotFoundError(f"Source face image not found: {SOURCE_FACE_PATH}")
    if not INSWAPPER_PATH.exists():
        raise FileNotFoundError(f"Swapper model not found: {INSWAPPER_PATH}")

    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    PROTECTED_DIR.mkdir(parents=True, exist_ok=True)
    INSIGHTFACE_HOME.mkdir(parents=True, exist_ok=True)


def init_onnx_providers():
    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        log.warning("CUDAExecutionProvider not available. Falling back to CPU. Available providers: %s", providers)
        return ["CPUExecutionProvider"], -1

    cuda_options = {
        "device_id": 0,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "do_copy_in_default_stream": True,
    }
    return [("CUDAExecutionProvider", cuda_options), ("CPUExecutionProvider", {})], 0


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    denom = na * nb
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    emb = embedding.astype(np.float32).reshape(-1)
    norm = np.linalg.norm(emb)
    if norm == 0:
        return emb
    return emb / norm


def bbox_area(bbox: np.ndarray) -> float:
    return max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))


def iou(box_a, box_b) -> float:
    xA = max(float(box_a[0]), float(box_b[0]))
    yA = max(float(box_a[1]), float(box_b[1]))
    xB = min(float(box_a[2]), float(box_b[2]))
    yB = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    denom = area_a + area_b - inter_area
    if denom <= 0:
        return 0.0
    return inter_area / denom


def face_score(face) -> float:
    det_score = float(getattr(face, "det_score", 1.0) or 1.0)
    return bbox_area(face.bbox) * det_score


def select_best_face(faces):
    return max(faces, key=face_score)


def deduplicate_faces(faces: list, iou_thr: float = IOU_DEDUP) -> list:
    if not faces:
        return []

    sorted_faces = sorted(faces, key=lambda f: bbox_area(f.bbox), reverse=True)
    kept = []
    for face in sorted_faces:
        if all(iou(face.bbox, existing.bbox) <= iou_thr for existing in kept):
            kept.append(face)
    return kept


def shift_face(face, dx: int, dy: int, width: int, height: int):
    face.bbox[0] = np.clip(face.bbox[0] + dx, 0, width - 1)
    face.bbox[1] = np.clip(face.bbox[1] + dy, 0, height - 1)
    face.bbox[2] = np.clip(face.bbox[2] + dx, 1, width)
    face.bbox[3] = np.clip(face.bbox[3] + dy, 1, height)
    if face.kps is not None:
        face.kps[:, 0] = np.clip(face.kps[:, 0] + dx, 0, width - 1)
        face.kps[:, 1] = np.clip(face.kps[:, 1] + dy, 0, height - 1)
    return face


def clamp_bbox_to_frame(bbox: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width - 1, int(bbox[0])))
    y1 = max(0, min(height - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(width, int(bbox[2])))
    y2 = max(y1 + 1, min(height, int(bbox[3])))
    return x1, y1, x2, y2


def should_blur_face(face, min_face_size: int = MIN_FACE_SIZE, det_score_threshold: float = BLUR_DET_SCORE) -> bool:
    width = float(face.bbox[2] - face.bbox[0])
    height = float(face.bbox[3] - face.bbox[1])
    det_score = float(getattr(face, "det_score", 1.0) or 1.0)
    if face.kps is None:
        return True
    if min(width, height) < max(BLUR_MIN_SIZE, int(min_face_size * 1.75)):
        return True
    if det_score < det_score_threshold:
        return True
    return False


def blur_face_region(frame: np.ndarray, bbox: np.ndarray, margin: float = 0.15) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = expand_bbox(bbox, width, height, margin=margin)
    x1, y1, x2, y2 = clamp_bbox_to_frame(np.array([x1, y1, x2, y2]), width, height)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame

    roi_h, roi_w = roi.shape[:2]
    kernel_w = max(9, ((roi_w // 4) * 2) + 1)
    kernel_h = max(9, ((roi_h // 4) * 2) + 1)
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kernel_w, kernel_h), 0)
    return frame


def expand_bbox(bbox: np.ndarray, width: int, height: int, margin: float = TRACK_MARGIN) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    nx1 = max(0, int(x1 - bw * margin))
    ny1 = max(0, int(y1 - bh * margin))
    nx2 = min(width, int(x2 + bw * margin))
    ny2 = min(height, int(y2 + bh * margin))
    return nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2)


def get_faces_robust(img: np.ndarray, app: FaceAnalysis, iou_thr: float = IOU_DEDUP) -> list:
    all_faces = []

    faces_normal = app.get(img)
    if faces_normal:
        all_faces.extend(faces_normal)

    h, w = img.shape[:2]
    pad = int(max(h, w) * 0.25)
    padded_img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[128, 128, 128])
    faces_padded = app.get(padded_img)
    if faces_padded:
        for face in faces_padded:
            shift_face(face, -pad, -pad, w, h)
        all_faces.extend(faces_padded)

    return deduplicate_faces(all_faces, iou_thr=iou_thr)


def detect_faces_tiled(
    img: np.ndarray,
    app: FaceAnalysis,
    iou_thr: float = IOU_DEDUP,
    grid_size: int = SMALL_FACE_GRID,
    overlap: float = TILE_OVERLAP,
) -> list:
    height, width = img.shape[:2]
    if grid_size <= 1 or min(height, width) < 720:
        return []

    tile_faces = []
    base_tile_w = max(1, int(np.ceil(width / grid_size)))
    base_tile_h = max(1, int(np.ceil(height / grid_size)))
    margin_x = int(base_tile_w * overlap)
    margin_y = int(base_tile_h * overlap)

    for gy in range(grid_size):
        for gx in range(grid_size):
            x1 = max(0, gx * base_tile_w - margin_x)
            y1 = max(0, gy * base_tile_h - margin_y)
            x2 = min(width, (gx + 1) * base_tile_w + margin_x)
            y2 = min(height, (gy + 1) * base_tile_h + margin_y)
            tile_faces.extend(detect_faces_in_crop(img, app, (x1, y1, x2, y2), iou_thr=iou_thr))

    return deduplicate_faces(tile_faces, iou_thr=iou_thr)


def detect_faces_in_crop(
    img: np.ndarray,
    app: FaceAnalysis,
    crop_box: tuple[int, int, int, int],
    iou_thr: float = IOU_DEDUP,
) -> list:
    x1, y1, x2, y2 = crop_box
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return []

    crop_faces = app.get(crop)
    if not crop_faces:
        return []

    height, width = img.shape[:2]
    shifted_faces = [shift_face(face, x1, y1, width, height) for face in crop_faces]
    return deduplicate_faces(shifted_faces, iou_thr=iou_thr)


def filter_faces_by_size(faces: list, min_face_size: int = MIN_FACE_SIZE) -> list:
    filtered = []
    for face in faces:
        w = face.bbox[2] - face.bbox[0]
        h = face.bbox[3] - face.bbox[1]
        if w >= min_face_size and h >= min_face_size:
            filtered.append(face)
    return filtered


def build_identity_embedding(app: FaceAnalysis, img: np.ndarray) -> np.ndarray | None:
    embeddings: list[np.ndarray] = []
    for variant in (img, cv2.flip(img, 1)):
        faces = get_faces_robust(variant, app)
        if not faces:
            continue
        embeddings.append(normalize_embedding(select_best_face(faces).embedding.copy()))

    if not embeddings:
        return None
    return normalize_embedding(np.mean(np.stack(embeddings), axis=0))


def load_protected_embeddings(app: FaceAnalysis, protected_dir: Path):
    embeddings = []
    original_thresh = None
    if "detection" in app.models:
        original_thresh = app.models["detection"].det_thresh
        app.models["detection"].det_thresh = 0.1

    for p in protected_dir.glob("*"):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        embedding = build_identity_embedding(app, img)
        if embedding is None:
            continue
        embeddings.append(embedding)
        log.info("Protected face loaded: %s", p.name)

    if "detection" in app.models and original_thresh is not None:
        app.models["detection"].det_thresh = original_thresh

    return embeddings


def is_protected(face_embedding: np.ndarray, protected_embeddings: list[np.ndarray], threshold: float) -> bool:
    normalized = normalize_embedding(face_embedding)
    return any(cosine_similarity(normalized, emb) >= threshold for emb in protected_embeddings)


def detect_faces_for_frame(
    frame: np.ndarray,
    app: FaceAnalysis,
    tracked_faces: list,
    frame_idx: int,
    tracking_interval: int = TRACKING_INTERVAL,
) -> list:
    if not tracked_faces or frame_idx <= 1 or ((frame_idx - 1) % tracking_interval == 0):
        raw_faces = get_faces_robust(frame, app, iou_thr=IOU_DEDUP)
        grid_size = 3 if max(frame.shape[:2]) >= 1920 else SMALL_FACE_GRID
        raw_faces = deduplicate_faces(
            raw_faces + detect_faces_tiled(frame, app, iou_thr=IOU_DEDUP, grid_size=grid_size),
            iou_thr=IOU_DEDUP,
        )
    else:
        height, width = frame.shape[:2]
        tracked_candidates = []
        for tracked_face in tracked_faces:
            crop_box = expand_bbox(tracked_face.bbox, width, height)
            tracked_candidates.extend(detect_faces_in_crop(frame, app, crop_box, iou_thr=IOU_DEDUP))

        raw_faces = deduplicate_faces(tracked_candidates, iou_thr=IOU_DEDUP)
        if len(raw_faces) < max(1, len(tracked_faces) // 2):
            raw_faces = get_faces_robust(frame, app, iou_thr=IOU_DEDUP)
            grid_size = 3 if max(frame.shape[:2]) >= 1920 else SMALL_FACE_GRID
            raw_faces = deduplicate_faces(
                raw_faces + detect_faces_tiled(frame, app, iou_thr=IOU_DEDUP, grid_size=grid_size),
                iou_thr=IOU_DEDUP,
            )

    return deduplicate_faces(filter_faces_by_size(raw_faces), iou_thr=IOU_DEDUP)


# -----------------------------
# Threaded IO
# -----------------------------
class FileVideoStream:
    def __init__(self, path: Path, queue_size: int):
        self.stream = cv2.VideoCapture(str(path))
        if not self.stream.isOpened():
            raise RuntimeError(f"Could not open video: {path}")

        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = False

        self.total_frames = int(self.stream.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.stream.get(cv2.CAP_PROP_FPS))
        self.width = int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _update(self):
        while not self.stopped:
            if self.q.full():
                time.sleep(0.005)
                continue

            ok, frame = self.stream.read()
            if not ok:
                self.stop()
                break
            self.q.put(frame)

    def read(self):
        return self.q.get()

    def running(self):
        return not (self.stopped and self.q.empty())

    def stop(self):
        self.stopped = True
        try:
            self.stream.release()
        except Exception:
            pass


class VideoWriterThread:
    def __init__(self, path: Path, fps: float, width: int, height: int, queue_size: int):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open writer: {path}")

        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _update(self):
        while True:
            if self.stopped and self.q.empty():
                break

            try:
                frame = self.q.get(timeout=0.05)
            except queue.Empty:
                continue

            self.writer.write(frame)
            self.q.task_done()

        self.writer.release()

    def write(self, frame):
        self.q.put(frame)

    def stop(self):
        self.stopped = True
        self.thread.join()


# -----------------------------
# Main
# -----------------------------
def main():
    ensure_paths()

    # Make InsightFace cache persistent (important for Docker)
    os.environ.setdefault("INSIGHTFACE_HOME", str(INSIGHTFACE_HOME))

    providers, ctx_id = init_onnx_providers()
    log.info("ONNX providers: %s", [p[0] if isinstance(p, tuple) else p for p in providers])

    # Face detector / embedder
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=DET_SIZE)
    if "detection" in app.models:
        app.models["detection"].det_thresh = DET_THRESH

    # Swapper model
    swapper = get_model(str(INSWAPPER_PATH), providers=providers)

    # Source face
    source_img = cv2.imread(str(SOURCE_FACE_PATH))
    if source_img is None:
        raise RuntimeError(f"Could not read source face image: {SOURCE_FACE_PATH}")

    original_thresh = None
    if "detection" in app.models:
        original_thresh = app.models["detection"].det_thresh
        app.models["detection"].det_thresh = 0.1

    source_faces = get_faces_robust(source_img, app, iou_thr=IOU_DEDUP)
    if not source_faces:
        raise ValueError(f"No face found in source image: {SOURCE_FACE_PATH}")

    source_face = select_best_face(source_faces)

    if "detection" in app.models and original_thresh is not None:
        app.models["detection"].det_thresh = original_thresh

    # Protected faces
    protected_embeddings = load_protected_embeddings(app, PROTECTED_DIR)

    log.info("Input: %s", INPUT_VIDEO.name)
    log.info("Output: %s", OUTPUT_VIDEO.name)
    log.info("Protected embeddings: %d", len(protected_embeddings))

    fvs = FileVideoStream(INPUT_VIDEO, queue_size=QUEUE_SIZE).start()
    time.sleep(0.5)

    writer = VideoWriterThread(
        OUTPUT_VIDEO, fps=fvs.fps, width=fvs.width, height=fvs.height, queue_size=QUEUE_SIZE
    ).start()

    pbar = tqdm(total=fvs.total_frames if fvs.total_frames > 0 else None, desc="Processing")
    tracked_faces = []
    frame_idx = 0

    try:
        while fvs.running():
            frame = fvs.read()
            if frame is None:
                break
            frame_idx += 1

            faces = detect_faces_for_frame(frame, app, tracked_faces, frame_idx)
            tracked_faces = faces
            for face in faces:
                if not is_protected(face.embedding, protected_embeddings, SIMILARITY_THRESHOLD):
                    try:
                        if should_blur_face(face):
                            frame = blur_face_region(frame, face.bbox)
                        else:
                            frame = swapper.get(frame, face, source_face, paste_back=True)
                    except Exception:
                        frame = blur_face_region(frame, face.bbox)

            writer.write(frame)
            pbar.update(1)

    except KeyboardInterrupt:
        log.warning("Interrupted by user.")
    finally:
        fvs.stop()
        writer.stop()
        pbar.close()

    log.info("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.error("Fatal error: %s", e)
        sys.exit(1)
