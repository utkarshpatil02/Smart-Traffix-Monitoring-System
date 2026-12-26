"""
Junction API routes
"""
from threading import Lock
from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..core.database import get_db
from ..models.junction import Junction, RiskSnapshot
from ..schemas.junction import JunctionCreate, JunctionUpdate, JunctionOut, RiskSnapshotOut

router = APIRouter(prefix="/junctions", tags=["junctions"])
_create_lock = Lock()


@router.get("/", response_model=List[JunctionOut])
def list_junctions(db: Session = Depends(get_db)):
    return db.query(Junction).all()


@router.post("/", response_model=JunctionOut, status_code=201)
def create_junction(payload: JunctionCreate, db: Session = Depends(get_db)):
    with _create_lock:
        existing_names = db.query(Junction.name).all()
        if any(name.strip().casefold() == payload.name.casefold() for (name,) in existing_names):
            raise HTTPException(409, "A junction with that name already exists")
        junction = Junction(**payload.model_dump())
        db.add(junction)
        db.commit()
        db.refresh(junction)
    return junction


@router.get("/{junction_id}", response_model=JunctionOut)
def get_junction(junction_id: int, db: Session = Depends(get_db)):
    j = db.query(Junction).get(junction_id)
    if not j:
        raise HTTPException(404, "Junction not found")
    return j


@router.put("/{junction_id}", response_model=JunctionOut)
def update_junction(junction_id: int, payload: JunctionUpdate, db: Session = Depends(get_db)):
    j = db.query(Junction).get(junction_id)
    if not j:
        raise HTTPException(404, "Junction not found")
    for k, v in payload.dict(exclude_none=True).items():
        setattr(j, k, v)
    db.commit()
    db.refresh(j)
    return j


@router.delete("/{junction_id}", status_code=204)
def delete_junction(junction_id: int, db: Session = Depends(get_db)):
    j = db.query(Junction).get(junction_id)
    if not j:
        raise HTTPException(404, "Junction not found")
    db.delete(j)
    db.commit()


@router.get("/{junction_id}/risk-history", response_model=List[RiskSnapshotOut])
def risk_history(
    junction_id: int,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    snaps = (
        db.query(RiskSnapshot)
        .filter(RiskSnapshot.junction_id == junction_id)
        .order_by(RiskSnapshot.timestamp.desc())
        .limit(limit)
        .all()
    )
    return snaps


@router.get("/{junction_id}/danger-fingerprint")
def danger_fingerprint(junction_id: int, db: Session = Depends(get_db)):
    j = db.query(Junction).get(junction_id)
    if not j:
        raise HTTPException(404, "Junction not found")
    return j.danger_fingerprint or {}
