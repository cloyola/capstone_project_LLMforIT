from typing import Literal
from pydantic import BaseModel, Field

RootCause = Literal[
    "shipping", "billing", "returns", "product", "account", "other"
]
Sentiment = Literal["positive", "neutral", "negative", "mixed"]

class TicketAnalysis(BaseModel):
    root_cause: RootCause
    sentiment: Sentiment
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=240)