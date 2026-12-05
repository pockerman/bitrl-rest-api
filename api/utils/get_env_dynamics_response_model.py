from typing import Any

from pydantic import BaseModel


class GetEnvDynamicsResponseModel(BaseModel):
    dynamics: Any
