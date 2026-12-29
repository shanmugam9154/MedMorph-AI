"""SQLAlchemy database models for ANATOX AI PostgreSQL persistence."""

from datetime import datetime, timezone
import os
from typing import Optional

from sqlalchemy import DateTime, Integer, JSON, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class AnalysisRecord(Base):
    """De-identified analysis summary stored in PostgreSQL."""

    __tablename__ = "anatox_analyses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pipeline: Mapped[str] = mapped_column(String(32), nullable=False)
    input_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_label: Mapped[str] = mapped_column(String(180), nullable=False)
    modality: Mapped[str] = mapped_column(String(64), nullable=False)
    organ_key: Mapped[str] = mapped_column(String(32), nullable=False)
    overall_status: Mapped[str] = mapped_column(String(32), nullable=False)
    extraction_confidence: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detection_confidence: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    summary_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def get_session_factory():
    """Returns a SQLAlchemy sessionmaker only when DATABASE_URL is configured."""
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        return None
    engine = create_engine(database_url, pool_pre_ping=True, future=True)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)
