from pydantic import BaseModel


class DiscreteAction(BaseModel):
    action: int


class ContinuousAction(BaseModel):
    action: float


class ContinuousVectorAction(BaseModel):
    action: list[float]


class DiscreteVectorAction(BaseModel):
    """One discrete action for each environment of a vector environment"""
    action: list[int]
