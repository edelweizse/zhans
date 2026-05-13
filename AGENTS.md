# PROJECT KNOWLEDGE BASE

**Generated:** 2026-05-14
**Commit:** N/A (no git repo)
**Branch:** N/A

## OVERVIEW
Face anonymization for video streams. Detects faces via InsightFace (buffalo_l), swaps identities with InSwapper-128, blurs faces too small/low-confidence, and protects specified identities from modification. Streamlit web UI + CLI batch mode.

## STRUCTURE
```
. /
├── app.py           # Streamlit web UI (1087 lines) — batch processing, metrics, tiled detection
├── run_video.py     # CLI single-video mode (541 lines) — threaded read/write, lighter features
├── Dockerfile       # nvidia/cuda:11.8.0 → streamlit on :8501
├── docker-compose.yml
├── requirements.txt
├── inputs/          # Source videos + donor/protected images
├── outputs/         # Processed results (auto-created)
└── weights/         # ONNX models (inswapper_128.onnx manual, buffalo_l auto-downloaded)
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Web UI entry | `app.py` L733 `main()` | Streamlit with sidebar controls, batch upload |
| CLI entry | `run_video.py` L449 `main()` | Single video, hardcoded input/output paths |
| Face detection | `app.py` L280 `detect_faces_for_frame()` | Tiled + ROI tracking; `run_video.py` L326 has simpler version |
| Model loading | `app.py` L373 `load_models()` | InsightFace app init + swapper; `run_video.py` inlines in `main()` |
| Face swap | `app.py` L558 | `swapper.get(out_frame, face, donor_face, paste_back=True)` |
| Blur fallback | `app.py` L140 `blur_face_region()` | Gaussian blur when swap fails / face too small |
| Identity protection | `app.py` L344 `build_protected_embeddings()` | Cosine similarity against protected set |
| Metrics (SSIM/PSR) | `app.py` L570-610 | Only in `app.py`; `run_video.py` has no metrics |
| Video encoding | `app.py` L643 `convert_to_h264()` | ffmpeg H.264 conversion post-processing |
| Threading | `run_video.py` L362,408 | `FileVideoStream` + `VideoWriterThread` classes |

## CODE MAP
| Symbol | Type | Location | Role |
|--------|------|----------|------|
| `main()` | fn | `app.py#L733`, `run_video.py#L449` | Entry point |
| `process_video()` | fn | `app.py#L435` | Core single-video processing loop |
| `load_models()` | fn | `app.py#L373` | InsightFace + swapper init |
| `detect_faces_for_frame()` | fn | `app.py#L280`, `run_video.py#L326` | Multi-pass face detection |
| `detect_faces_tiled()` | fn | `app.py#L207`, `run_video.py#L225` | Tiled grid detection |
| `deduplicate_faces()` | fn | `app.py#L162`, `run_video.py#L136` | IoU-based dedup |
| `blur_face_region()` | fn | `app.py#L140`, `run_video.py#L180` | Gaussian face blur |
| `is_protected()` | fn | `app.py#L363`, `run_video.py#L321` | Identity check |
| `build_protected_embeddings()` | fn | `app.py#L344`, `run_video.py#L296` | Embed protected faces |
| `FileVideoStream` | class | `run_video.py#L362` | Threaded video read |
| `VideoWriterThread` | class | `run_video.py#L408` | Threaded video write |
| `convert_to_h264()` | fn | `app.py#L643` | ffmpeg H.264 transcode |

## CONVENTIONS
- No linter, formatter, or type checker configs. Raw Python.
- Type hints used inconsistently — some functions have full annotations, others bare.
- Constants at module level, UPPER_CASE in `run_video.py`, prefixed `DEFAULT_` in `app.py`.
- Functions ordered bottom-up (helpers first, orchestration last).
- Default parameter values stored as module-level constants (e.g., `DEFAULT_FRAME_STRIDE = 1`).

## ANTI-PATTERNS (THIS PROJECT)
- **NO identity manipulation**: README explicitly restricts use to research, academic, and privacy protection purposes only.

## UNIQUE STYLES
- Significant code duplication between `app.py` and `run_video.py`: ~20 helper functions duplicated (cosine_similarity, normalize_embedding, iou, deduplicate_faces, blur_face_region, etc.). Make parallel changes in both files.
- `app.py` is the canonical, more complete version. `run_video.py` is a stripped-down CLI variant with its own threading classes.
- Russian-language UI labels in Streamlit sidebar help text.

## COMMANDS
```bash
# Web UI (GPU)
streamlit run app.py

# CLI mode (edit hardcoded paths in run_video.py first)
python run_video.py

# Docker
docker compose up -d
```

## NOTES
- Weights (`inswapper_128.onnx`) must be downloaded manually — see README table for Google Drive link. InsightFace buffalo_l models are auto-downloaded on first run.
- GPU (CUDA) expected. Falls back to CPU with warning but performance will be poor.
- No test suite. No CI/CD pipeline.
- Input/output directories are hardcoded in `run_video.py`; update before use.
