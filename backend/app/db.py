from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, create_engine, event, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


class Resume(Base):
    __tablename__ = "resumes"

    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    raw_text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class JD(Base):
    __tablename__ = "jds"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(255), default="")
    company: Mapped[str] = mapped_column(String(255), default="")
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Analysis(Base):
    """一次备考分析：JD + 简历 -> 考点清单（三色标记）。"""

    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(primary_key=True)
    jd_id: Mapped[int] = mapped_column(ForeignKey("jds.id"), index=True)
    resume_id: Mapped[int] = mapped_column(ForeignKey("resumes.id"), index=True)
    status: Mapped[str] = mapped_column(String(32), default="pending")  # pending/running/done/failed
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    jd: Mapped["JD"] = relationship()
    resume: Mapped["Resume"] = relationship()


class Question(Base):
    """考点下的练习题（出题 Agent 产出）。"""

    __tablename__ = "questions"

    id: Mapped[int] = mapped_column(primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    topic: Mapped[str] = mapped_column(String(255))
    question: Mapped[str] = mapped_column(Text)
    reference_answer: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(32), default="llm")  # rag / llm
    rag_refs: Mapped[list | None] = mapped_column(JSON, nullable=True)  # RAG 命中的知识片段来源
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class StudyTask(Base):
    """学习计划中的一天一项：一道题，可打卡。"""

    __tablename__ = "study_tasks"

    id: Mapped[int] = mapped_column(primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id"))
    day_index: Mapped[int] = mapped_column()  # 第几天，从 0 开始
    scheduled_date: Mapped[str] = mapped_column(String(10))  # YYYY-MM-DD
    topic: Mapped[str] = mapped_column(String(255))
    done: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Interview(Base):
    """一次模拟面试会话。逐轮对话状态存 LangGraph checkpointer（data/graph.db），
    本表只存会话元信息与最终报告，便于列表展示。"""

    __tablename__ = "interviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    topic: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(16), default="active")  # active / finished / failed
    max_rounds: Mapped[int] = mapped_column(default=3)
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    analysis: Mapped["Analysis"] = relationship()


_engine = None
_SessionLocal = None


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})

        def _enable_fk(dbapi_conn, _):
            # SQLite 默认不执行外键约束，显式打开
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        event.listen(_engine, "connect", _enable_fk)

        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
        Base.metadata.create_all(_engine)
    return _engine


def get_session():
    """FastAPI 依赖注入用：请求级会话，用完自动关闭。"""
    get_engine()
    session = _SessionLocal()
    try:
        yield session
    finally:
        session.close()


def make_session():
    """后台线程等脱离请求生命周期场景用的独立会话。"""
    get_engine()
    return _SessionLocal()


def _reset_engines():
    """测试专用：丢弃模块级 engine 缓存，让下一次 get_engine 读新配置。"""
    global _engine, _SessionLocal
    _engine = None
    _SessionLocal = None
