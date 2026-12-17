
from typing import Literal

from pydantic import BaseModel, Field


class ExplanationRequest(BaseModel):
    model_variant: Literal[
        "model_a_all_features",
        "model_b_without_duration",
    ] = "model_b_without_duration"

    age: int = Field(ge=18, le=100)
    job: str = "management"
    marital: str = "married"
    education: str = "tertiary"
    default: str = "no"
    balance: int = 1000
    housing: str = "no"
    loan: str = "no"
    contact: str = "cellular"
    day_of_week: int = Field(default=15, ge=1, le=31)
    month: str = "may"
    duration: int | None = Field(default=None, ge=0)
    campaign: int = Field(default=1, ge=1)
    pdays: int = -1
    previous: int = Field(default=0, ge=0)
    poutcome: str = "unknown"


class ExplanationResponse(BaseModel):
    model_variant: str
    prediction: int
    prediction_label: str
    subscription_probability: float
    explanation: dict
    computation_time_ms: float
