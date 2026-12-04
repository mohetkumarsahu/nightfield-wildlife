from pydantic import BaseModel
from typing import List


class Detection(BaseModel):
    bbox_xyxy: List[float]
    confidence: float
    class_id: int
    class_name: str


class Track(BaseModel):
    track_id: str
    bbox_xyxy: List[float]
    class_name: str
    confidence: float
    confirmed: bool


class DetectionResponse(BaseModel):
    detector: str
    tracker: str
    detections: List[Detection]
    tracks: List[Track]