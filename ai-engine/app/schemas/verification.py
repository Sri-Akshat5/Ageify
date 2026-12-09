from typing import List, Optional
from pydantic import BaseModel


class ImageRequest(BaseModel):
    imageBase64: str
    landmarkConfiguration: int = 68


class AgeVerifyRequest(BaseModel):
    imageBase64: Optional[str] = None
    framesBase64: Optional[List[str]] = None
    minimumAge: Optional[int] = None


class AgeAggregateRequest(BaseModel):
    frameAges: List[float]
    frameSharpness: List[float]
