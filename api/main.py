"""Read-only research API over held-out applicants.  uvicorn api.main:app"""
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from creditrisk import DISCLAIMER, SYNTHETIC_WARNING
from creditrisk.service import Scorer

app = FastAPI(title="Credit risk research prototype", description=DISCLAIMER)


@lru_cache
def get_scorer():
    try:
        return Scorer()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


def wrap(scorer, payload):
    notice = f"{DISCLAIMER} {SYNTHETIC_WARNING}" if scorer.synthetic else DISCLAIMER
    return {"notice": notice, **payload}


def require(scorer, applicant_id):
    if applicant_id not in scorer.data.index:
        raise HTTPException(404, "Applicant is not in the held-out set")


class Assumptions(BaseModel):
    threshold: float = Field(ge=0, le=1)
    lgd: float = Field(0.45, ge=0, le=1)
    ead: float = Field(1.0, ge=0, le=1.5)
    margin: float = Field(0.10, ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok", "notice": DISCLAIMER}


@app.get("/applicants/{applicant_id}")
def score(applicant_id: int, scorer: Scorer = Depends(get_scorer)):
    require(scorer, applicant_id)
    return wrap(scorer, scorer.score(applicant_id))


@app.get("/applicants/{applicant_id}/explanation")
def explanation(applicant_id: int, scorer: Scorer = Depends(get_scorer)):
    require(scorer, applicant_id)
    return wrap(scorer, {"contributions": scorer.explanation(applicant_id)})


@app.post("/simulate")
def simulate(body: Assumptions, scorer: Scorer = Depends(get_scorer)):
    return wrap(scorer, scorer.simulate(**body.model_dump()))
