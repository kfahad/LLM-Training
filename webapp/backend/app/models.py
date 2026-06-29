from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


class Phase(Base):
    __tablename__ = "phases"
    id: Mapped[int] = mapped_column(primary_key=True)
    number: Mapped[int] = mapped_column(Integer, unique=True, index=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True)
    title: Mapped[str] = mapped_column(String(200))

    docs: Mapped[list["Doc"]] = relationship(
        back_populates="phase", order_by="Doc.order_idx", cascade="all, delete-orphan"
    )
    note: Mapped["Note"] = relationship(back_populates="phase", uselist=False)


class Doc(Base):
    __tablename__ = "docs"
    __table_args__ = (UniqueConstraint("phase_id", "slug", name="uq_doc_phase_slug"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    phase_id: Mapped[int] = mapped_column(ForeignKey("phases.id"))
    slug: Mapped[str] = mapped_column(String(128), index=True)
    title: Mapped[str] = mapped_column(String(300))
    order_idx: Mapped[int] = mapped_column(Integer, default=0)
    body_md: Mapped[str] = mapped_column(Text, default="")

    # Activity (one per doc). Nullable if a doc has no practice activity.
    has_activity: Mapped[bool] = mapped_column(Boolean, default=False)
    activity_goal: Mapped[str] = mapped_column(Text, default="")
    activity_task: Mapped[str] = mapped_column(Text, default="")
    activity_done_when: Mapped[str] = mapped_column(Text, default="")
    activity_stretch: Mapped[str] = mapped_column(Text, default="")
    stub_path: Mapped[str] = mapped_column(String(256), default="")
    stub_code: Mapped[str] = mapped_column(Text, default="")
    # True if the activity can run in the numpy/pandas/matplotlib sandbox.
    runnable: Mapped[bool] = mapped_column(Boolean, default=True)

    phase: Mapped["Phase"] = relationship(back_populates="docs")
    progress: Mapped["Progress"] = relationship(back_populates="doc", uselist=False)
    saved: Mapped["SavedCode"] = relationship(back_populates="doc", uselist=False)


class Progress(Base):
    __tablename__ = "progress"
    id: Mapped[int] = mapped_column(primary_key=True)
    doc_id: Mapped[int] = mapped_column(ForeignKey("docs.id"), unique=True)
    done: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    doc: Mapped["Doc"] = relationship(back_populates="progress")


class SavedCode(Base):
    __tablename__ = "saved_code"
    id: Mapped[int] = mapped_column(primary_key=True)
    doc_id: Mapped[int] = mapped_column(ForeignKey("docs.id"), unique=True)
    code: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    doc: Mapped["Doc"] = relationship(back_populates="saved")


class Note(Base):
    __tablename__ = "notes"
    id: Mapped[int] = mapped_column(primary_key=True)
    phase_id: Mapped[int] = mapped_column(ForeignKey("phases.id"), unique=True)
    content: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    phase: Mapped["Phase"] = relationship(back_populates="note")
