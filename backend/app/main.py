import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from threading import Lock
from xmlrpc.client import Fault

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .database import Base, SessionLocal, engine, get_db
from .models import InjectedFault, Link, Metric
from .schemas import FaultRequest
from .simulator import DEFAULT_LINKS, FAULT_TYPES, NetworkSimulator


TICK_SECONDS = 2
simulator = NetworkSimulator(DEFAULT_LINKS)
Lock = Lock()

def setup_database():
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        for link in DEFAULT_LINKS:
            db.add(link(**link))

            db.execute(
                update(InjectedFault)
                .where(InjectedFault.ended_at.is_(None))
                .values(ended_at=datetime.now(timezone.utc))
            )
        db.commit()


def run_tick():
    now = datetime.now(timezone.utc)
    with lock,SessionLocal as db:
        faulty_before= set(simulator.faults)
        raedings = simulator.step()
        finished=faulty_before - set(simulator.faults)
        for reading in raedings:
            db.add(Metric(ts=now, **reading))
            if finished:
                db.execute(
                    update(InjectedFault)
                    .where(InjectedFault.link_id.in_(finished))
                    .where(InjectedFault.ended_at.is_(None))
                    .values(ended_at=now)
                )
        db.commit()

        async def simulator_loop():
            while True:
                try:
                    await asyncio.to_thread(run_tick)
                except Exception as error:
                    print("tick error:", error)
                await asyncio.sleep(TICK_SECONDS)
        asynccontextmanager
        async def lifespan(app):
            setup_database()
            task = asyncio.create_task(simulator_loop())
            yield
            task.cancel()
            app = FastAPI(title="Network Fault Copilot", lifespan=lifespan)



    app = FastAPI(title="Network Fault Copilot")

@app.get("/helth")
def health():
    return {"status": "ok"}
@app.get("/links")
def get_links(db: Session = Depends(get_db)):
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

@app.get("/simulator/fault-types")
def get_fault_types():
    return FAULT_TYPES

@app.post("/simulator/Faults", status_code=201)
def inject_fault(fault_request: FaultRequest, db: Session = Depends(get_db)):

    with lock:
        try:
            simulator.inject(
                fault_request.link_id,
                fault_request.fault_type,
                fault_request.duration_ticks,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))

        db.add(
            InjectedFault(
                link_id=fault_request.link_id,
                fault_type=fault_request.fault_type,
                started_at=datetime.now(timezone.utc),
            )
        )
        db.commit()

        return Fault 
    @app.get("/simulator/faults")
    def list_faults(db: Session = Depends(get_db)):
        return db.scalars(select(InjectedFault).order_by(InjectedFault.id.desc())).all()
    