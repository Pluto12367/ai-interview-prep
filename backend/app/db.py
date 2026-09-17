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
    # 列表页汇总（落库时冗余存储，避免列表查询拉全部 result JSON）
    position: Mapped[str] = mapped_column(String(255), default="")
    topic_total: Mapped[int] = mapped_column(default=0)
    gap_count: Mapped[int] = mapped_column(default=0)
    # 目标面试日期 YYYY-MM-DD（可选，驱动学习计划倒排）
    interview_date: Mapped[str | None] = mapped_column(String(10), nullable=True)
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
    # 自评掌握度：known 会 / fuzzy 模糊 / unknown 不会；None = 未自评
    mastery: Mapped[str | None] = mapped_column(String(16), nullable=True)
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


def _migrate_columns(engine) -> None:
    """create_all 只建新表、不会给旧表加列：这里补历史版本缺的列（幂等，已存在则跳过）。"""
    from sqlalchemy import text

    ddl = [
        ("analyses", "position", "VARCHAR(255) DEFAULT ''"),
        ("analyses", "topic_total", "INTEGER DEFAULT 0"),
        ("analyses", "gap_count", "INTEGER DEFAULT 0"),
        ("analyses", "interview_date", "VARCHAR(10) DEFAULT NULL"),
        ("study_tasks", "mastery", "VARCHAR(16) DEFAULT NULL"),
    ]
    with engine.begin() as conn:
        for table, col, col_type in ddl:
            try:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}"))
            except Exception:  # noqa: BLE001 列已存在（duplicate column）
                pass


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        url = settings.database_url
        # check_same_thread 是 SQLite 专属参数，换其他库时不能传
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _engine = create_engine(url, connect_args=connect_args)

        def _enable_fk(dbapi_conn, _):
            # SQLite 默认不执行外键约束，显式打开
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        if url.startswith("sqlite"):
            event.listen(_engine, "connect", _enable_fk)

        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
        Base.metadata.create_all(_engine)
        if url.startswith("sqlite"):
            _migrate_columns(_engine)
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
