from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    MODERATE = "MODERATE"
    LOW = "LOW"


class DrugInfo(BaseModel):
    name: str
    drugbank_id: Optional[str] = None
    node_id: Optional[int] = None
    in_nlem: bool
    status: str  # mapped | mapped_non_nlem | not_in_dataset | unknown


class InteractionResult(BaseModel):
    drug1: str
    drug2: str
    has_interaction: bool
    class_id: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity: Severity
    description: str
    recommendation: str
    drugbank_type_id: Optional[int] = None
    drug1_nlem: bool
    drug2_nlem: bool


class ScreeningRequest(BaseModel):
    drugs: list[str] = Field(..., min_items=2, max_items=20, example=["Warfarin", "Aspirin", "Metformin"])
    confidence_threshold: float = Field(default=0.30, ge=0.0, le=1.0)


class SummaryStats(BaseModel):
    total_pairs: int
    critical: int
    moderate: int
    low: int
    no_interaction: int
    errors: int


class ScreeningResponse(BaseModel):
    drugs: list[DrugInfo]
    interactions: list[InteractionResult]
    no_interaction: list[InteractionResult]
    errors: list[dict]
    summary: SummaryStats


class PairRequest(BaseModel):
    drug1: str
    drug2: str
    confidence_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
