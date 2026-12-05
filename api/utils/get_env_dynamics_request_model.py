from typing import Optional

from pydantic import BaseModel, Field


class GetEnvDynamicsRequestModel(BaseModel):
    state_id: int = Field(description="The state")
    action_id: Optional[int] = Field(default=None,
                                     description="The action; all the actions of the state if "
                                                 "it is missing or negative")
