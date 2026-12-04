from fastapi import APIRouter, HTTPException, Query

from app.services.history_service import history_service


router = APIRouter(tags=["Detection History"])


# ======================================================
# GET HISTORY STATISTICS
# ======================================================

@router.get("/history/stats")
def get_history_statistics():

    try:
        return {
            "success": True,
            "statistics": history_service.get_statistics()
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch statistics: {str(exc)}"
        )


# ======================================================
# LIST HISTORY
# ======================================================

@router.get("/history")
def get_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    analysis_type: str = Query(
        None,
        pattern="^(image|video)$"
    ),
    status: str = Query(None)
):

    try:
        result = history_service.list_history(
            page=page,
            page_size=page_size,
            analysis_type=analysis_type,
            status=status
        )

        return {
            "success": True,
            **result
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch history: {str(exc)}"
        )


# ======================================================
# GET HISTORY BY ID
# ======================================================

@router.get("/history/{analysis_id}")
def get_history_by_id(analysis_id: str):

    try:
        record = history_service.get_history(analysis_id)

        if record is None:
            raise HTTPException(
                status_code=404,
                detail="Analysis history not found"
            )

        return {
            "success": True,
            "record": record
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch analysis: {str(exc)}"
        )


# ======================================================
# DELETE HISTORY BY ID
# ======================================================

@router.delete("/history/{analysis_id}")
def delete_history_by_id(analysis_id: str):

    try:
        deleted = history_service.delete_history(analysis_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Analysis history not found"
            )

        return {
            "success": True,
            "message": "History record deleted successfully",
            "analysis_id": analysis_id
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete history: {str(exc)}"
        )