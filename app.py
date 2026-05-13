import os
import cv2
import time
import shutil
import tempfile
import subprocess
import gc
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
import onnxruntime as ort
from skimage.metrics import structural_similarity as calculate_ssim

from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
INSIGHTFACE_HOME = WEIGHTS_DIR / "insightface"
INSWAPPER_PATH = WEIGHTS_DIR / "inswapper_128.onnx"
OUTPUTS_DIR = BASE_DIR / "outputs"

WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
INSIGHTFACE_HOME.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("INSIGHTFACE_HOME", str(INSIGHTFACE_HOME))

DEFAULT_FRAME_STRIDE = 1
DEFAULT_SIMILARITY_THRESHOLD = 0.45
DEFAULT_DET_THRESH = 0.35  
DEFAULT_MIN_FACE_SIZE = 12
DEFAULT_IOU_DEDUP = 0.45
DEFAULT_TRACKING_INTERVAL = 3
DEFAULT_TRACK_MARGIN = 0.35
DEFAULT_BLUR_MIN_SIZE = 28
DEFAULT_BLUR_DET_SCORE = 0.55
DEFAULT_TILE_OVERLAP = 0.30
DEFAULT_SMALL_FACE_GRID = 2

st.set_page_config(page_title="Face Anonymizer", layout="wide")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.flatten()
    b = b.flatten()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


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


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    emb = embedding.astype(np.float32).reshape(-1)
    norm = np.linalg.norm(emb)
    if norm == 0:
        return emb
    return emb / norm


def face_score(face) -> float:
    det_score = float(getattr(face, "det_score", 1.0) or 1.0)
    return bbox_area(face.bbox) * det_score


def select_best_face(faces: list):
    return max(faces, key=face_score)


def expand_bbox(bbox: np.ndarray, width: int, height: int, margin: float = DEFAULT_TRACK_MARGIN) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    nx1 = max(0, int(x1 - bw * margin))
    ny1 = max(0, int(y1 - bh * margin))
    nx2 = min(width, int(x2 + bw * margin))
    ny2 = min(height, int(y2 + bh * margin))
    return nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2)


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


def should_blur_face(face, min_face_size: int, det_score_threshold: float = DEFAULT_BLUR_DET_SCORE) -> bool:
    width = float(face.bbox[2] - face.bbox[0])
    height = float(face.bbox[3] - face.bbox[1])
    det_score = float(getattr(face, "det_score", 1.0) or 1.0)
    if face.kps is None:
        return True
    if min(width, height) < max(DEFAULT_BLUR_MIN_SIZE, int(min_face_size * 1.75)):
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
    blurred = cv2.GaussianBlur(roi, (kernel_w, kernel_h), 0)
    frame[y1:y2, x1:x2] = blurred
    return frame


def sanitize_stem(name: str) -> str:
    stem = Path(name).stem
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem)
    return safe.strip("_") or "video"


def deduplicate_faces(faces: list, iou_thr: float = DEFAULT_IOU_DEDUP) -> list:
    if not faces:
        return []

    sorted_faces = sorted(faces, key=lambda f: bbox_area(f.bbox), reverse=True)
    kept = []

    for face in sorted_faces:
        keep = True
        for existing in kept:
            if iou(face.bbox, existing.bbox) > iou_thr:
                keep = False
                break
        if keep:
            kept.append(face)

    return kept


def get_faces_robust(img: np.ndarray, face_app: FaceAnalysis, iou_thr: float = DEFAULT_IOU_DEDUP) -> list:
    all_faces = []
    
    faces_normal = face_app.get(img)
    if faces_normal:
        all_faces.extend(faces_normal)
        
    h, w = img.shape[:2]
    pad = int(max(h, w) * 0.25)
    padded_img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[128, 128, 128])
    
    faces_padded = face_app.get(padded_img)
    if faces_padded:
        for f in faces_padded:
            f.bbox[0] -= pad
            f.bbox[1] -= pad
            f.bbox[2] -= pad
            f.bbox[3] -= pad
            if f.kps is not None:
                f.kps[:, 0] -= pad
                f.kps[:, 1] -= pad
        all_faces.extend(faces_padded)
        
    return deduplicate_faces(all_faces, iou_thr=iou_thr)


def detect_faces_tiled(
    img: np.ndarray,
    face_app: FaceAnalysis,
    iou_thr: float = DEFAULT_IOU_DEDUP,
    grid_size: int = DEFAULT_SMALL_FACE_GRID,
    overlap: float = DEFAULT_TILE_OVERLAP,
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
            tile_faces.extend(
                detect_faces_in_crop(img, face_app, (x1, y1, x2, y2), iou_thr=iou_thr)
            )

    return deduplicate_faces(tile_faces, iou_thr=iou_thr)


def detect_faces_in_crop(
    img: np.ndarray,
    face_app: FaceAnalysis,
    crop_box: tuple[int, int, int, int],
    iou_thr: float = DEFAULT_IOU_DEDUP,
) -> list:
    x1, y1, x2, y2 = crop_box
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return []

    crop_faces = face_app.get(crop)
    if not crop_faces:
        return []

    height, width = img.shape[:2]
    shifted_faces = [shift_face(face, x1, y1, width, height) for face in crop_faces]
    return deduplicate_faces(shifted_faces, iou_thr=iou_thr)


def filter_faces_by_size(faces: list, min_face_size: int) -> list:
    filtered = []
    for face in faces:
        w = face.bbox[2] - face.bbox[0]
        h = face.bbox[3] - face.bbox[1]
        if w >= min_face_size and h >= min_face_size:
            filtered.append(face)
    return filtered


def build_identity_embedding(face_app: FaceAnalysis, img: np.ndarray) -> np.ndarray | None:
    embeddings: list[np.ndarray] = []
    for variant in (img, cv2.flip(img, 1)):
        faces = get_faces_robust(variant, face_app)
        if not faces:
            continue
        embeddings.append(normalize_embedding(select_best_face(faces).embedding.copy()))

    if not embeddings:
        return None
    return normalize_embedding(np.mean(np.stack(embeddings), axis=0))


def detect_faces_for_frame(
    frame: np.ndarray,
    face_app: FaceAnalysis,
    exhaustive_search: bool,
    iou_dedup_thr: float,
    min_face_size: int,
    tracked_faces: list,
    frame_idx: int,
    tracking_interval: int,
    small_face_boost: bool,
) -> list:
    if exhaustive_search or not tracked_faces or frame_idx <= 1 or ((frame_idx - 1) % tracking_interval == 0):
        raw_faces = get_faces_robust(frame, face_app, iou_thr=iou_dedup_thr)
        if small_face_boost:
            grid_size = 3 if max(frame.shape[:2]) >= 1920 else DEFAULT_SMALL_FACE_GRID
            raw_faces = deduplicate_faces(
                raw_faces + detect_faces_tiled(frame, face_app, iou_thr=iou_dedup_thr, grid_size=grid_size),
                iou_thr=iou_dedup_thr,
            )
    else:
        height, width = frame.shape[:2]
        tracked_candidates = []
        for tracked_face in tracked_faces:
            crop_box = expand_bbox(tracked_face.bbox, width, height)
            tracked_candidates.extend(
                detect_faces_in_crop(frame, face_app, crop_box, iou_thr=iou_dedup_thr)
            )

        raw_faces = deduplicate_faces(tracked_candidates, iou_thr=iou_dedup_thr)
        if len(raw_faces) < max(1, len(tracked_faces) // 2):
            raw_faces = get_faces_robust(frame, face_app, iou_thr=iou_dedup_thr)
            if small_face_boost:
                grid_size = 3 if max(frame.shape[:2]) >= 1920 else DEFAULT_SMALL_FACE_GRID
                raw_faces = deduplicate_faces(
                    raw_faces + detect_faces_tiled(frame, face_app, iou_thr=iou_dedup_thr, grid_size=grid_size),
                    iou_thr=iou_dedup_thr,
                )

    faces = filter_faces_by_size(raw_faces, min_face_size)
    return deduplicate_faces(faces, iou_thr=iou_dedup_thr)


def decode_uploaded_image(uploaded_file) -> np.ndarray | None:
    if uploaded_file is None:
        return None
    
    uploaded_file.seek(0)
    data = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    if data.size == 0:
        return None
    
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None

    h, w = img.shape[:2]
    max_dim = 1024
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    return img


def build_protected_embeddings(face_app: FaceAnalysis, protected_images: list[np.ndarray]) -> list[np.ndarray]:
    protected_embeddings: list[np.ndarray] = []
    
    original_thresh = None
    if 'detection' in face_app.models:
        original_thresh = face_app.models['detection'].det_thresh
        face_app.models['detection'].det_thresh = 0.1
        
    for img in protected_images:
        embedding = build_identity_embedding(face_app, img)
        if embedding is not None:
            protected_embeddings.append(embedding)
        
    if 'detection' in face_app.models and original_thresh is not None:
        face_app.models['detection'].det_thresh = original_thresh
        
    return protected_embeddings


def is_protected(face_embedding: np.ndarray, protected_embeddings: list[np.ndarray], threshold: float) -> bool:
    normalized = normalize_embedding(face_embedding)
    for pe in protected_embeddings:
        if cosine_similarity(normalized, pe) >= threshold:
            return True
    return False



@st.cache_resource(show_spinner="Loading InsightFace and Swapper models...")
def load_models(det_size: tuple[int, int]):
    buffalo_dir = INSIGHTFACE_HOME / "models" / "buffalo_l"
    buffalo_dir.mkdir(parents=True, exist_ok=True)

    if not list(buffalo_dir.glob("*.onnx")):
        print("Downloading InsightFace buffalo_l models...")
        buffalo_zip = WEIGHTS_DIR / "buffalo_l.zip"
        buffalo_url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

        urllib.request.urlretrieve(buffalo_url, str(buffalo_zip))

        with tempfile.TemporaryDirectory() as tmp_dir:
            with zipfile.ZipFile(buffalo_zip, "r") as zip_ref:
                zip_ref.extractall(tmp_dir)

            for root, _, files in os.walk(tmp_dir):
                for file in files:
                    if file.endswith(".onnx"):
                        shutil.move(os.path.join(root, file), str(buffalo_dir / file))

        if buffalo_zip.exists():
            os.remove(buffalo_zip)

        print("Buffalo_l models installed successfully!")

    if not INSWAPPER_PATH.exists():
        raise FileNotFoundError(
            f"Missing model file: {INSWAPPER_PATH}. "
            f"Please download inswapper_128.onnx manually and place it into {WEIGHTS_DIR}"
        )

    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" in providers:
        provider_options = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
            "CPUExecutionProvider",
        ]
        ctx_id = 0
    else:
        provider_options = ["CPUExecutionProvider"]
        ctx_id = -1

    face_app = FaceAnalysis(
        name="buffalo_l",
        root=str(INSIGHTFACE_HOME),
        providers=provider_options,
    )
    face_app.prepare(ctx_id=ctx_id, det_size=det_size)

    swapper = get_model(str(INSWAPPER_PATH), providers=provider_options)

    return face_app, swapper



def process_video(
    face_app: FaceAnalysis,
    swapper,
    input_video_path: str,
    donor_img: np.ndarray,
    protected_embeddings: list[np.ndarray],
    similarity_threshold: float,
    frame_stride: int,
    det_thresh: float,
    calc_metrics: bool = False,
    draw_boxes: bool = False,
    min_face_size: int = DEFAULT_MIN_FACE_SIZE,
    iou_dedup_thr: float = DEFAULT_IOU_DEDUP,
    exhaustive_search: bool = True,
    small_face_boost: bool = True,
    progress_bar=None,
    status_placeholder=None,
    status_prefix: str = "",
) -> tuple[str | None, str | None, dict | None]:
    
    original_det_size = face_app.det_size
    face_app.det_size = (640, 640) 

    if 'detection' in face_app.models:
        face_app.models['detection'].det_thresh = 0.1

    donor_faces = get_faces_robust(donor_img, face_app, iou_dedup_thr)
    
    face_app.det_size = original_det_size
    if 'detection' in face_app.models:
        face_app.models['detection'].det_thresh = det_thresh

    if not donor_faces:
        return None, "No face found in donor image. Check image resolution or face size.", None

    donor_face = select_best_face(donor_faces)
    tracking_interval = 1 if exhaustive_search else DEFAULT_TRACKING_INTERVAL

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        return None, "Cannot open input video.", None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp_out_path = tmp_out.name
    tmp_out.close()

    writer = cv2.VideoWriter(
        tmp_out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        return None, "Cannot create output writer.", None

    progress = progress_bar or st.progress(0.0)
    status = status_placeholder or st.empty()

    start = time.time()
    frame_idx = 0
    processed_frames = 0

    total_faces_detected = 0
    faces_swapped = 0
    faces_protected = 0
    faces_blurred = 0

    total_ssim = 0.0
    psr_successes = 0
    metrics_computed_faces = 0
    tracked_faces = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            should_process = (frame_stride <= 1) or (frame_idx % frame_stride == 0)
            if not should_process:
                writer.write(frame)
                continue

            orig_frame = frame.copy() if calc_metrics else None

            faces = detect_faces_for_frame(
                frame=frame,
                face_app=face_app,
                exhaustive_search=exhaustive_search,
                iou_dedup_thr=iou_dedup_thr,
                min_face_size=min_face_size,
                tracked_faces=tracked_faces,
                frame_idx=processed_frames + 1,
                tracking_interval=tracking_interval,
                small_face_boost=small_face_boost,
            )
            tracked_faces = faces

            total_faces_detected += len(faces)
            boxes_to_draw = []
            out_frame = frame.copy()
            swapped_faces_in_frame = []

            for face in faces:
                is_face_protected = False

                if protected_embeddings and is_protected(face.embedding, protected_embeddings, similarity_threshold):
                    faces_protected += 1
                    is_face_protected = True
                else:
                    try:
                        if should_blur_face(face, min_face_size):
                            out_frame = blur_face_region(out_frame, face.bbox)
                            faces_blurred += 1
                        else:
                            out_frame = swapper.get(out_frame, face, donor_face, paste_back=True)
                            faces_swapped += 1
                            if calc_metrics:
                                swapped_faces_in_frame.append(face)
                    except Exception:
                        out_frame = blur_face_region(out_frame, face.bbox)
                        faces_blurred += 1

                if draw_boxes:
                    color = (0, 255, 0) if is_face_protected else (0, 0, 255)
                    boxes_to_draw.append((face.bbox.astype(int), color))

            if calc_metrics and orig_frame is not None:
                try:
                    if swapped_faces_in_frame:
                        new_faces = face_app.get(out_frame)
                        for source_face in swapped_faces_in_frame:
                            if not new_faces:
                                break
                            matched_face = max(new_faces, key=lambda nf: iou(source_face.bbox, nf.bbox))
                            if iou(source_face.bbox, matched_face.bbox) <= 0.05:
                                continue
                            sim = cosine_similarity(source_face.embedding, matched_face.embedding)
                            if sim < 0.35:
                                psr_successes += 1
                            metrics_computed_faces += 1

                    gray_orig = cv2.cvtColor(orig_frame, cv2.COLOR_BGR2GRAY)
                    gray_swapped = cv2.cvtColor(out_frame, cv2.COLOR_BGR2GRAY)
                    score, _ = calculate_ssim(gray_orig, gray_swapped, full=True)
                    total_ssim += score
                except Exception:
                    pass

            for bbox, color in boxes_to_draw:
                x1, y1, x2, y2 = bbox.tolist()
                cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)

            writer.write(out_frame)
            processed_frames += 1

            if total > 0 and processed_frames % 5 == 0:
                progress.progress(min(frame_idx / total, 1.0))
                fps_proc = processed_frames / max(time.time() - start, 1e-6)
                status.text(
                    f"{status_prefix}Processed frames: {frame_idx}/{total} | Effective FPS: {fps_proc:.2f}"
                )

    finally:
        cap.release()
        writer.release()

    total_time = time.time() - start
    avg_fps = processed_frames / total_time if total_time > 0 else 0.0

    final_psr = (psr_successes / metrics_computed_faces) if metrics_computed_faces > 0 else 0.0
    final_ssim = (total_ssim / processed_frames) if processed_frames > 0 else 0.0
    final_pu = 0.6 * final_psr + 0.4 * final_ssim
    progress.progress(1.0)
    status.text(f"{status_prefix}Completed in {total_time:.1f}s | Average FPS: {avg_fps:.2f}")

    stats = {
        "total_frames": frame_idx,
        "processed_frames": processed_frames,
        "total_faces": total_faces_detected,
        "swapped_faces": faces_swapped,
        "protected_faces": faces_protected,
        "blurred_faces": faces_blurred,
        "time_sec": round(total_time, 1),
        "avg_fps": round(avg_fps, 1),
        "calc_metrics": calc_metrics,
        "psr": final_psr,
        "ssim": final_ssim,
        "pu": final_pu,
        "det_thresh": det_thresh,
        "min_face_size": min_face_size,
        "exhaustive": exhaustive_search,
        "tracking_interval": tracking_interval,
        "small_face_boost": small_face_boost,
    }

    return tmp_out_path, None, stats



def convert_to_h264(input_path: str, output_name: str | None = None) -> str | None:
    output_stem = sanitize_stem(output_name or f"result_{int(time.time())}")
    out_path = str(OUTPUTS_DIR / f"{output_stem}_{int(time.time())}.mp4")
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        out_path,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path
    except subprocess.CalledProcessError:
        return None
    finally:
        try:
            os.remove(input_path)
        except OSError:
            pass


def save_uploaded_video(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    uploaded_file.seek(0)
    tmp_in.write(uploaded_file.read())
    tmp_in_path = tmp_in.name
    tmp_in.close()
    return tmp_in_path


def build_stats_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    numeric_columns = [
        "processed_frames",
        "total_faces",
        "swapped_faces",
        "blurred_faces",
        "protected_faces",
        "time_sec",
        "avg_fps",
        "psr",
        "ssim",
        "pu",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "processed_frames" in df.columns and "total_faces" in df.columns:
        df["faces_per_100_frames"] = np.where(
            df["processed_frames"] > 0,
            (df["total_faces"] / df["processed_frames"]) * 100.0,
            0.0,
        )

    if "total_faces" in df.columns:
        df["swap_rate_pct"] = np.where(
            df["total_faces"] > 0,
            (df["swapped_faces"] / df["total_faces"]) * 100.0,
            0.0,
        )
        df["blur_rate_pct"] = np.where(
            df["total_faces"] > 0,
            (df["blurred_faces"] / df["total_faces"]) * 100.0,
            0.0,
        )

    return df


def create_results_archive(result_paths: list[str], report_csv: str) -> str | None:
    if not result_paths and not report_csv:
        return None

    archive_path = str(OUTPUTS_DIR / f"batch_results_{int(time.time())}.zip")
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for result_path in result_paths:
            archive.write(result_path, arcname=Path(result_path).name)
        if report_csv:
            archive.writestr("report.csv", report_csv)
    return archive_path



def main():
    st.sidebar.title("Settings")

    donor_file = st.sidebar.file_uploader("Donor face image", type=["jpg", "jpeg", "png"])
    protected_files = st.sidebar.file_uploader(
        "Protected faces",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    similarity_threshold = st.sidebar.slider(
        "Protected similarity threshold",
        0.30,
        0.80,
        DEFAULT_SIMILARITY_THRESHOLD,
        0.01,
    )

    frame_stride = st.sidebar.selectbox(
        "Frame stride (speed)",
        options=[1, 2, 3, 4],
        index=0,
    )

    det_mode = st.sidebar.selectbox(
        "Detection size",
        options=["1280 (Extreme Crowd)", "960 (Find small faces)", "640 (Standard)", "320 (Faster)"],
        index=1,
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("InsightFace Advanced")

    exhaustive_search = st.sidebar.checkbox(
        "Exhaustive full-frame search",
        value=False,
        help="Полный multi-pass поиск в каждом кадре. Самый тяжёлый режим, но полезен для экстремально плотной толпы.",
    )

    det_thresh = st.sidebar.slider(
        "Detection Confidence",
        0.05,
        0.90,
        DEFAULT_DET_THRESH,
        0.05,
        help="Порог уверенности детектора. Установлен низко (0.35) для максимизации находок.",
    )

    min_face_size = st.sidebar.slider(
        "Min face size (px)",
        8,
        128,
        DEFAULT_MIN_FACE_SIZE,
        2,
        help="Игнорировать лица меньше этого размера в пикселях.",
    )

    iou_dedup_thr = st.sidebar.slider(
        "Dedup IoU threshold",
        0.20,
        0.80,
        DEFAULT_IOU_DEDUP,
        0.01,
        help="Убирает перекрывающиеся лица-дубликаты.",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Quality Analysis")

    calc_metrics = st.sidebar.checkbox(
        "Compute metrics (SSIM, PSR, PU)",
        value=False,
    )

    draw_boxes = st.sidebar.checkbox(
        "Draw bounding boxes",
        value=False,
    )

    small_face_boost = st.sidebar.checkbox(
        "Small / distant face boost",
        value=True,
        help="Добавляет tiled multi-scale проходы на полных кадрах. Лучше ловит далёкие лица, но немного снижает FPS.",
    )

    if det_mode.startswith("320"):
        det_size = (320, 320)
    elif det_mode.startswith("640"):
        det_size = (640, 640)
    elif det_mode.startswith("960"):
        det_size = (960, 960)
    else:
        det_size = (1280, 1280)

    st.title("Crowd Monitoring Face Anonymizer")
    st.caption("Adaptive face detection + temporal ROI tracking + InSwapper")
    st.markdown("Open app locally: [http://localhost:8501/](http://localhost:8501/)")

    video_files = st.file_uploader(
        "Input videos",
        type=["mp4", "mov", "avi"],
        accept_multiple_files=True,
    )

    if not donor_file:
        st.info("Upload a donor face image in the sidebar.")
        return

    if not video_files:
        st.info("Upload one or more videos to process.")
        return

    try:
        face_app, swapper = load_models(det_size)
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        return

    donor_img = decode_uploaded_image(donor_file)
    if donor_img is None:
        st.error("Cannot read donor image.")
        return

    protected_images: list[np.ndarray] = []
    for pf in protected_files or []:
        img = decode_uploaded_image(pf)
        if img is not None:
            protected_images.append(img)

    protected_embeddings = build_protected_embeddings(face_app, protected_images)

    if protected_files and not protected_embeddings:
        st.warning("Protected images uploaded, but no faces were detected in them.")

    if st.button("Start Batch Processing"):
        overall_progress = st.progress(0.0)
        overall_status = st.empty()
        video_progress = st.progress(0.0)
        video_status = st.empty()

        batch_rows: list[dict] = []
        result_entries: list[dict] = []
        total_videos = len(video_files)

        for index, video_file in enumerate(video_files, start=1):
            overall_status.text(f"Preparing {index}/{total_videos}: {video_file.name}")
            tmp_in_path = save_uploaded_video(video_file)

            try:
                raw_out, err, stats = process_video(
                    face_app=face_app,
                    swapper=swapper,
                    input_video_path=tmp_in_path,
                    donor_img=donor_img,
                    protected_embeddings=protected_embeddings,
                    similarity_threshold=similarity_threshold,
                    frame_stride=frame_stride,
                    det_thresh=det_thresh,
                    calc_metrics=calc_metrics,
                    draw_boxes=draw_boxes,
                    min_face_size=min_face_size,
                    iou_dedup_thr=iou_dedup_thr,
                    exhaustive_search=exhaustive_search,
                    small_face_boost=small_face_boost,
                    progress_bar=video_progress,
                    status_placeholder=video_status,
                    status_prefix=f"[{index}/{total_videos}] {video_file.name} | ",
                )

                if err:
                    batch_rows.append(
                        {
                            "video_name": video_file.name,
                            "status": "failed",
                            "error": err,
                        }
                    )
                    result_entries.append(
                        {
                            "video_name": video_file.name,
                            "status": "failed",
                            "error": err,
                            "result_path": None,
                            "stats": None,
                        }
                    )
                    continue

                final_path = convert_to_h264(raw_out, output_name=f"{sanitize_stem(video_file.name)}_anonymized")
                if not final_path:
                    error_message = "FFmpeg conversion failed."
                    batch_rows.append(
                        {
                            "video_name": video_file.name,
                            "status": "failed",
                            "error": error_message,
                        }
                    )
                    result_entries.append(
                        {
                            "video_name": video_file.name,
                            "status": "failed",
                            "error": error_message,
                            "result_path": None,
                            "stats": stats,
                        }
                    )
                    continue

                batch_rows.append(
                    {
                        "video_name": video_file.name,
                        "status": "done",
                        "processed_frames": stats["processed_frames"],
                        "total_faces": stats["total_faces"],
                        "swapped_faces": stats["swapped_faces"],
                        "blurred_faces": stats["blurred_faces"],
                        "protected_faces": stats["protected_faces"],
                        "time_sec": stats["time_sec"],
                        "avg_fps": stats["avg_fps"],
                        "psr": stats["psr"] if calc_metrics else np.nan,
                        "ssim": stats["ssim"] if calc_metrics else np.nan,
                        "pu": stats["pu"] if calc_metrics else np.nan,
                    }
                )
                result_entries.append(
                    {
                        "video_name": video_file.name,
                        "status": "done",
                        "error": None,
                        "result_path": final_path,
                        "stats": stats,
                    }
                )
            finally:
                try:
                    os.remove(tmp_in_path)
                except OSError:
                    pass
                gc.collect()

            overall_progress.progress(index / total_videos)
            overall_status.text(f"Completed {index}/{total_videos}: {video_file.name}")

        overall_progress.progress(1.0)
        overall_status.text("Batch processing finished.")

        completed_rows = [row for row in batch_rows if row.get("status") == "done"]
        stats_df = build_stats_dataframe(batch_rows)

        if completed_rows:
            st.success(f"Processed {len(completed_rows)} of {total_videos} video(s).")
        else:
            st.error("No videos were processed successfully.")

        st.divider()
        st.subheader("Batch Summary")

        if completed_rows:
            total_faces = int(sum(row.get("total_faces", 0) for row in completed_rows))
            total_swapped = int(sum(row.get("swapped_faces", 0) for row in completed_rows))
            total_blurred = int(sum(row.get("blurred_faces", 0) for row in completed_rows))
            total_protected = int(sum(row.get("protected_faces", 0) for row in completed_rows))
            total_time = float(sum(row.get("time_sec", 0.0) for row in completed_rows))
            mean_fps = float(np.mean([row.get("avg_fps", 0.0) for row in completed_rows]))

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Videos Done", len(completed_rows))
            s2.metric("Faces Detected", total_faces)
            s3.metric("Faces Swapped", total_swapped)
            s4.metric("Faces Blurred", total_blurred)

            s5, s6, s7 = st.columns(3)
            s5.metric("Protected Faces", total_protected)
            s6.metric("Total Time", f"{total_time:.1f} sec")
            s7.metric("Mean FPS", f"{mean_fps:.2f}")

        st.markdown(
            f"""
            **Detection Engine:** InsightFace RetinaFace  
            **Det Size:** {det_size[0]}x{det_size[1]}  
            **Exhaustive Search:** {exhaustive_search}  
            **Small Face Boost:** {small_face_boost}  
            **Min face size:** {min_face_size} px
            """
        )

        if not stats_df.empty:
            st.subheader("Per-Video Statistics")
            st.dataframe(stats_df, use_container_width=True)

            report_csv = stats_df.to_csv(index=False)
            st.download_button(
                "Download CSV report",
                report_csv,
                file_name="batch_report.csv",
                mime="text/csv",
            )

            completed_result_paths = [
                entry["result_path"] for entry in result_entries if entry.get("result_path")
            ]
            archive_path = create_results_archive(completed_result_paths, report_csv)
            if archive_path:
                with open(archive_path, "rb") as archive_file:
                    st.download_button(
                        "Download all results (.zip)",
                        archive_file,
                        file_name=Path(archive_path).name,
                        mime="application/zip",
                    )

        st.divider()
        st.subheader("Processed Videos")

        for entry in result_entries:
            label = f"{entry['video_name']} | {entry['status']}"
            with st.expander(label, expanded=entry["status"] == "done"):
                if entry["status"] != "done":
                    st.error(entry.get("error") or "Processing failed.")
                    continue

                result_path = entry["result_path"]
                stats = entry["stats"]
                st.video(result_path)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Frames", stats["processed_frames"])
                c2.metric("Faces", stats["total_faces"])
                c3.metric("Swapped", stats["swapped_faces"])
                c4.metric("Blurred", stats["blurred_faces"])

                c5, c6, c7 = st.columns(3)
                c5.metric("Protected", stats["protected_faces"])
                c6.metric("FPS", stats["avg_fps"])
                c7.metric("Time", f"{stats['time_sec']} sec")

                if stats["calc_metrics"]:
                    c8, c9, c10 = st.columns(3)
                    c8.metric("PSR", f"{stats['psr']:.2f}")
                    c9.metric("SSIM", f"{stats['ssim']:.3f}")
                    c10.metric("PU", f"{stats['pu']:.3f}")

                with open(result_path, "rb") as result_file:
                    st.download_button(
                        f"Download {entry['video_name']}",
                        result_file,
                        file_name=Path(result_path).name,
                        mime="video/mp4",
                        key=f"download_{Path(result_path).stem}",
                    )


if __name__ == "__main__":
    main()
