from datetime import datetime

from sqlalchemy import DateTime, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class Link(Base):
    __tablename__ = "links"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    city: Mapped[str]
    technology: Mapped[str]


class Metric(Base):
    __tablename__ = "metrics"

    id: Mapped[int] = mapped_column(primary_key=True)
    link_id: Mapped[int] = mapped_column(ForeignKey("links.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    latency_ms: Mapped[float | None]
    jitter_ms: Mapped[float | None]
    packet_loss_pct: Mapped[float]
    snr_db: Mapped[float | None]
    utilization_pct: Mapped[float]
    rain_mm_h: Mapped[float]


class InjectedFault (Base):
    __tablename__ = "injected_faults"

    id: Mapped[int] = mapped_column(primary_key=True)
    link_id: Mapped[int] = mapped_column(ForeignKey("links.id"), index=True)
    fault_type: Mapped[str]
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))