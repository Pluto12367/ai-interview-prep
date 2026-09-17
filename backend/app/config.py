from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_provider: str = "deepseek"
    llm_fallback_provider: str = "fake"
    fake_llm: bool = False
    # 评测 judge 专用模型（留空 = 与 llm_provider 相同；建议错开防自我偏好）
    eval_judge_provider: str = ""

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    glm_api_key: str = ""
    glm_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    glm_model: str = "glm-4-flash"

    database_url: str = f"sqlite:///{BASE_DIR / 'data' / 'app.db'}"
    upload_dir: str = str(BASE_DIR / "data" / "uploads")

    # 知识库
    chroma_dir: str = str(BASE_DIR / "data" / "chroma")
    embedding_provider: str = "glm"  # glm / fake
    glm_embedding_model: str = "embedding-3"
    rag_top_k: int = 3
    rag_hit_threshold: float = 0.35

    host: str = "127.0.0.1"
    port: int = 8000
    reload: bool = False  # 仅本地开发调试用；backend/run.py 读取
    # CORS 允许来源（逗号分隔）。部署到非本机访问时需加入实际来源
    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    return settings
