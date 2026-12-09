from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.image_utils import model_not_ready_response
from app.schemas.verification import AgeVerifyRequest
from app.services.age_service import execute_age_verification
from inference.runtime import ModelNotReadyError

router = APIRouter(prefix="/api/v1", tags=["Age Verification"])


@router.post("/verify-age")
def verify_age(req: AgeVerifyRequest) -> JSONResponse:
    try:
        return JSONResponse(status_code=200, content=execute_age_verification(req))
    except ModelNotReadyError as e:
        return model_not_ready_response(e.model_name)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"errorCode": "INVALID_IMAGE", "message": str(e)})
