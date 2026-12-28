import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ml.detector import FaultDetector

from .database import Base, SessionLocal, engine, get_db
from .models import Alert, InjectedFault, Link, Metric
from .schemas import FaultRequest
from .simulator import DEFAULT_LINKS, FAULT_TYPES, NetworkSimulator

TICK_SECONDS = 2
OPEN_AFTER = 2  # problem readings in a row before we raise an alert
CLOSE_AFTER = 3  # normal readings in a row before we resolve it

simulator = NetworkSimulator(DEFAULT_LINKS)
lock = Lock()
detector = None
streaks = {link["id"]: {"bad": 0, "good": 0} for link in DEFAULT_LINKS}


def setup_database():
    """Create the tables, and add the 6 links the first time we run."""
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        if db.scalar(select(Link)) is None:
            for link in DEFAULT_LINKS:
                db.add(Link(**link))
        now = datetime.now(timezone.utc)
        # Anything left open by a restart is closed, because memory was wiped.
        db.execute(
            update(InjectedFault).where(InjectedFault.ended_at.is_(None)).values(ended_at=now)
        )
        db.execute(
            update(Alert)
            .where(Alert.status == "open")
            .values(status="resolved", resolved_at=now)
        )
        db.commit()


def load_detector():
    """Load the AI models if they have been trained."""
    global detector
    try:
        detector = FaultDetector()
        print("AI models loaded")
    except FileNotFoundError:
        print("No trained models found. Run the training scripts to turn on detection.")


def update_alerts(db, results, now):
    """Open an alert after repeated problems, and resolve it after repeated normal readings."""
    for result in results:
        link_id = result["link_id"]
        streak = streaks[link_id]
        open_alert = db.scalar(
            select(Alert).where(Alert.link_id == link_id, Alert.status == "open")
        )

        if result["diagnosis"] == "normal":
            streak["bad"] = 0
            streak["good"] += 1
            if open_alert and streak["good"] >= CLOSE_AFTER:
                open_alert.status = "resolved"
                open_alert.resolved_at = now
            continue

        streak["good"] = 0
        streak["bad"] += 1

        if open_alert:
            # The diagnosis can get clearer as the fault develops.
            open_alert.diagnosis = result["diagnosis"]
            open_alert.confidence = result["confidence"]
            if result["reasons"]:
                open_alert.reasons = result["reasons"]
        elif streak["bad"] >= OPEN_AFTER:
            db.add(
                Alert(
                    link_id=link_id,
                    diagnosis=result["diagnosis"],
                    confidence=result["confidence"],
                    reasons=result["reasons"],
                    opened_at=now,
                )
            )


def run_tick():
    """Take readings, save them, close finished faults and let the AI check them."""
    now = datetime.now(timezone.utc)
    with lock, SessionLocal() as db:
        faulty_before = set(simulator.faults)
        readings = simulator.step()
        finished = faulty_before - set(simulator.faults)

        for reading in readings:
            db.add(Metric(ts=now, **reading))

        if finished:
            db.execute(
                update(InjectedFault)
                .where(InjectedFault.link_id.in_(finished))
                .where(InjectedFault.ended_at.is_(None))
                .values(ended_at=now)
            )

        if detector:
            update_alerts(db, detector.check(readings), now)

        db.commit()


async def simulation_loop():
    """Keep the simulator running in the background."""
    while True:
        try:
            await asyncio.to_thread(run_tick)
        except Exception as error:
            print("Tick failed:", error)
        await asyncio.sleep(TICK_SECONDS)


@asynccontextmanager
async def lifespan(app):
    setup_database()
    load_detector()
    task = asyncio.create_task(simulation_loop())
    yield
    task.cancel()


app = FastAPI(title="Network Fault Copilot", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "ai_loaded": detector is not None}


@app.get("/links")
def list_links(db: Session = Depends(get_db)):
    return db.scalars(select(Link).order_by(Link.id)).all()


@app.get("/links/{link_id}/metrics")
def get_metrics(link_id: int, limit: int = 20, db: Session = Depends(get_db)):
    if db.get(Link, link_id) is None:
        raise HTTPException(status_code=404, detail="Link not found")

    query = (
        select(Metric)
        .where(Metric.link_id == link_id)
        .order_by(Metric.id.desc())
        .limit(limit)
    )
    return db.scalars(query).all()


@app.get("/alerts")
def list_alerts(status: str | None = None, db: Session = Depends(get_db)):
    query = select(Alert).order_by(Alert.id.desc())
    if status:
        query = query.where(Alert.status == status)
    return db.scalars(query).all()


@app.get("/simulator/fault-types")
def list_fault_types():
    return FAULT_TYPES


@app.post("/simulator/faults", status_code=201)
def inject_fault(request: FaultRequest, db: Session = Depends(get_db)):
    with lock:
        try:
            simulator.inject(request.link_id, request.fault_type, request.duration_ticks)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))

        fault = InjectedFault(
            link_id=request.link_id,
            fault_type=request.fault_type,
            started_at=datetime.now(timezone.utc),
        )
        db.add(fault)
        db.commit()
        db.refresh(fault)
    return fault


@app.get("/simulator/faults")
def list_faults(db: Session = Depends(get_db)):
    return db.scalars(select(InjectedFault).order_by(InjectedFault.id.desc())).all()