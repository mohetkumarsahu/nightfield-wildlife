
import os
import io
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    Query,
)
from fastapi.responses import FileResponse

from app.services.vision_pipeline import WildlifeVisionPipeline
from app.services.video_processor import VideoProcessor
from app.services.history_service import history_service
from app.services.history_persistence import (
    history_persistence_service,
)
from app.core.storage import VIDEO_OUTPUT_DIR


router = APIRouter()

pipeline = None

MAX_IMAGE_SIZE = 20 * 1024 * 1024
MAX_VIDEO_SIZE = 200 * 1024 * 1024

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv",
    ".webm", ".mpeg", ".mpg", ".m4v",
}

OUTPUT_DIR = VIDEO_OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# PIPELINE INITIALIZATION
# =========================================================

def get_pipeline():
    global pipeline

    if pipeline is None:
        pipeline = WildlifeVisionPipeline()

    return pipeline


# =========================================================
# HEALTH CHECK
# =========================================================

@router.get("/health")
def health_check():
    return {
        "status": "online",
        "service": "Nightfield API",
    }


# =========================================================
# MODEL STATUS
# =========================================================

@router.get("/ml/status")
def model_status():
    return {
        "detector": "YOLOv8 Wildlife Detector",
        "tracker": "DeepSORT",
        "initialized": pipeline is not None,
        "status": "loaded" if pipeline is not None else "waiting",
    }


# =========================================================
# IMAGE DETECTION + HISTORY PERSISTENCE
# =========================================================

@router.post("/ml/detect-image")
async def detect_image(file: UploadFile = File(...)):

    try:
        # -------------------------------------------------
        # 1. Validate content type
        # -------------------------------------------------

        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="Please upload a valid image.",
            )

        # -------------------------------------------------
        # 2. Read and validate file size
        # -------------------------------------------------

        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        if len(contents) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image too large. Maximum size is 20 MB.",
            )

        # -------------------------------------------------
        # 3. Decode image
        # -------------------------------------------------

        try:
            image = Image.open(io.BytesIO(contents)).convert("RGB")
        except UnidentifiedImageError:
            raise HTTPException(
                status_code=422,
                detail="Uploaded file is not a valid image.",
            )

        frame = np.array(image)

        # -------------------------------------------------
        # 4. Run detection
        # -------------------------------------------------

        model = get_pipeline()
        results = model.process_frame(frame)

        if not isinstance(results, dict):
            raise RuntimeError(
                "Vision pipeline returned an invalid result."
            )

        # -------------------------------------------------
        # 5. Save history
        # -------------------------------------------------

        analysis_id = history_persistence_service.save_analysis(
            result=results,
            analysis_type="image",
            source_filename=Path(file.filename or "uploaded_image").name,
        )

        results["analysis_id"] = analysis_id

        # -------------------------------------------------
        # 6. Return results
        # -------------------------------------------------

        return results

    except HTTPException:
        raise

    except Exception as exc:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Image inference failed: {str(exc)}",
        )

    finally:
        await file.close()


# =========================================================
# DASHBOARD ANALYTICS
# =========================================================

@router.get("/ml/analytics")
def get_dashboard_analytics():

    try:
        return {
            "success": True,
            "analytics": history_service.get_statistics(),
        }

    except Exception as exc:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Analytics calculation failed: {str(exc)}",
        )


# =========================================================
# VIDEO DETECTION + PROCESSING + HISTORY
# =========================================================

@router.post("/ml/detect-video")
async def detect_video(
    file: UploadFile = File(...),
    frame_interval: int = Query(3, ge=1, le=60),
):

    temp_path = None

    try:
        # -------------------------------------------------
        # 1. Validate filename
        # -------------------------------------------------

        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="No video filename provided.",
            )

        original_filename = Path(file.filename).name
        extension = Path(original_filename).suffix.lower()

        if extension not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported video format.",
            )

        # -------------------------------------------------
        # 2. Save uploaded video to temporary file
        # -------------------------------------------------

        total_size = 0

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temp_file:

            temp_path = temp_file.name

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_VIDEO_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video too large. Maximum size is 200 MB.",
                    )

                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty.",
            )

        print("\n========== VIDEO UPLOAD DEBUG ==========")
        print("Original filename:", original_filename)
        print("Content type:", file.content_type)
        print("Temporary path:", temp_path)
        print("File exists:", os.path.exists(temp_path))
        print("File size:", os.path.getsize(temp_path))

        # -------------------------------------------------
        # 3. Validate video with OpenCV
        # -------------------------------------------------

        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():
            cap.release()

            raise HTTPException(
                status_code=422,
                detail=(
                    "OpenCV cannot open this video. "
                    "The file may be corrupted or use an unsupported codec. "
                    "Try converting it to H.264 MP4."
                ),
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        success, first_frame = cap.read()
        cap.release()

        print("Video opened:", True)
        print("FPS:", fps)
        print("Frames:", frame_count)
        print("Resolution:", width, "x", height)
        print("First frame readable:", success)
        print("========== END VIDEO DEBUG ==========\n")

        if not success or first_frame is None:
            raise HTTPException(
                status_code=422,
                detail="Video opened but its first frame could not be decoded.",
            )

        # -------------------------------------------------
        # 4. Process video
        # -------------------------------------------------

        print("Initializing VideoProcessor...")
        processor = VideoProcessor()

        print("Starting wildlife video processing...")

        results = processor.process_video(
            video_path=temp_path,
            frame_interval=frame_interval,
            max_frames=3000,
        )

        print("Video processing completed.")

        if not isinstance(results, dict):
            raise RuntimeError(
                "Video processor returned an invalid result."
            )

        # -------------------------------------------------
        # 5. Validate annotated output
        # -------------------------------------------------

        annotated_video = results.get("annotated_video") or {}
        output_filename = annotated_video.get("filename")

        if not output_filename:
            raise RuntimeError(
                "Video processor did not return an output filename."
            )

        # Prevent path traversal from model-generated filename
        if Path(output_filename).name != output_filename:
            raise RuntimeError(
                "Video processor returned an invalid output filename."
            )

        output_path = OUTPUT_DIR / output_filename

        if not output_path.is_file():
            raise RuntimeError(
                f"Annotated video was not generated: {output_path}"
            )

        if output_path.stat().st_size == 0:
            raise RuntimeError(
                "Generated annotated video is empty."
            )

        # -------------------------------------------------
        # 6. Save history in the new database
        # -------------------------------------------------

        print("Saving video analysis history...")

        results["annotated_path"] = str(output_path)

        analysis_id = history_persistence_service.save_analysis(
            result=results,
            analysis_type="video",
            source_filename=original_filename,
            source_path=None,
        )

        results["analysis_id"] = analysis_id
        results["history_id"] = analysis_id

        print("History saved. Analysis ID:", analysis_id)

        # -------------------------------------------------
        # 7. Return response
        # -------------------------------------------------

        return results

    except HTTPException:
        raise

    except Exception as exc:
        print("\n========== NIGHTFIELD VIDEO ERROR ==========")
        traceback.print_exc()
        print("Error message:", str(exc))
        print("========== END VIDEO ERROR ==========\n")

        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {str(exc)}",
        )

    finally:
        await file.close()

        # Remove temporary uploaded video
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
                print("Temporary video deleted:", temp_path)

            except OSError as cleanup_error:
                print(
                    "WARNING: Could not delete temporary video:",
                    cleanup_error,
                )


# =========================================================
# ANNOTATED VIDEO DOWNLOAD
# =========================================================

@router.get("/ml/videos/{filename}")
def download_annotated_video(filename: str):

    # -------------------------------------------------
    # 1. Validate filename
    # -------------------------------------------------

    if not filename or Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    if not filename.lower().endswith(".mp4"):
        raise HTTPException(
            status_code=400,
            detail="Only MP4 files can be downloaded.",
        )

    # -------------------------------------------------
    # 2. Locate output
    # -------------------------------------------------

    video_path = OUTPUT_DIR / filename

    print("\n========== VIDEO DOWNLOAD DEBUG ==========")
    print("Video directory:", OUTPUT_DIR)
    print("Requested video:", video_path)
    print("File exists:", video_path.is_file())

    if not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Annotated video not found.",
        )

    if video_path.stat().st_size == 0:
        raise HTTPException(
            status_code=404,
            detail="Annotated video file is empty.",
        )

    print("Video size:", video_path.stat().st_size)
    print("========== END DOWNLOAD DEBUG ==========\n")

    # -------------------------------------------------
    # 3. Return file
    # -------------------------------------------------

    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=filename,
    )


# =========================================================
# LEGACY HISTORY LIST - COMPATIBILITY ENDPOINT
# =========================================================

@router.get("/ml/history")
def get_video_history(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
):

    try:
        page = (offset // limit) + 1

        result = history_service.list_history(
            page=page,
            page_size=limit,
            analysis_type="video",
        )

        return {
            "limit": limit,
            "offset": offset,
            "total": result["pagination"]["total"],
            "records": result["items"],
        }

    except Exception as exc:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve video history: {str(exc)}",
        )


# =========================================================
# LEGACY HISTORY DETAIL - COMPATIBILITY ENDPOINT
# =========================================================

@router.get("/ml/history/{analysis_id}")
def get_video_history_record(analysis_id: str):

    try:
        record = history_service.get_history(analysis_id)

        if record is None:
            raise HTTPException(
                status_code=404,
                detail="History record not found.",
            )

        return record

    except HTTPException:
        raise

    except Exception as exc:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve history record: {str(exc)}",
        )


# =========================================================
# LEGACY HISTORY DELETE - COMPATIBILITY ENDPOINT
# =========================================================

@router.delete("/ml/history/{analysis_id}")
def delete_video_history(analysis_id: str):

    try:
        deleted = history_service.delete_history(analysis_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="History record not found.",
            )

        return {
            "success": True,
            "message": "History record deleted successfully.",
            "analysis_id": analysis_id,
        }

    except HTTPException:
        raise

    except Exception as exc:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete history record: {str(exc)}",
        )
