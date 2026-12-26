"""
Pydantic schemas for Junction and RiskSnapshot
"""
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
from datetime import datetime


# ── Junction ──────────────────────────────────────────────────────────────────

class JunctionBase(BaseModel):
    name: str
    location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    description: Optional[str] = None


class JunctionCreate(JunctionBase):
    name: str = Field(min_length=1, max_length=100)
    location: Optional[str] = Field(default=None, max_length=255)

    @field_validator("name", mode="before")
    @classmethod
    def trim_name(cls, value):
        return value.strip() if isinstance(value, str) else value


class JunctionUpdate(BaseModel):
    name: Optional[str] = None
    location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    description: Optional[str] = None


class JunctionOut(JunctionBase):
    id: int
    danger_fingerprint: Optional[Dict[str, Any]] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ── Risk Snapshot ─────────────────────────────────────────────────────────────

class RiskSnapshotOut(BaseModel):
    id: int
    junction_id: int
    timestamp: datetime
    risk_level: str
    risk_score: float
    near_miss_count: int
    violation_count: int
    vehicle_count: int
    avg_speed: float
    forecast_window_minutes: int

    class Config:
        from_attributes = True
