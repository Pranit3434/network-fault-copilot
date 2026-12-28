from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey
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


class InjectedFault(Base):
    """The true answer. Only for training and scoring, never for diagnosing."""

    __tablename__ = "injected_faults"

    id: Mapped[int] = mapped_column(primary_key=True)
    link_id: Mapped[int] = mapped_column(ForeignKey("links.id"))
    fault_type: Mapped[str]
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Alert(Base):
    """A problem the AI found on its own, from the readings alone."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(primary_key=True)
    link_id: Mapped[int] = mapped_column(ForeignKey("links.id"), index=True)
    diagnosis: Mapped[str]
    confidence: Mapped[float]
    reasons: Mapped[list] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(default="open")  # open or resolved
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))