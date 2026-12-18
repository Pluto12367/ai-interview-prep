from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_provider: str = "deepseek"
    # 备用模型：留空表示不降级；禁止配置为 fake（除非主通道本身就是 fake 联调模式）
    llm_fallback_provider: str = ""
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

    # 知识库
    chroma_dir: str = str(BASE_DIR / "data" / "chroma")
    embedding_provider: str = "glm"  # glm / fake
    glm_embedding_model: str = "embedding-3"
    rag_top_k: int = 3
    rag_hit_threshold: float = 0.35

    # 项目深挖（本地 Git 仓库 -> 面试包）
    repo_max_files: int = 800
    repo_max_file_chars: int = 20000
    repo_module_limit: int = 12
    # 允许扫描的本地根目录（逗号分隔）；默认仅用户主目录，避免任意目录读取
    repo_allowed_roots: str = str(Path.home())

    # 后台任务最大并发数（分析 / 项目深挖共用各自的注册表）
    max_background_jobs: int = 4
    # PDF 简历最大页数
    pdf_max_pages: int = 50

    # 可选访问令牌：设置后所有 /api/* 请求需携带 X-API-Token（或 Authorization: Bearer）
    api_token: str = ""

    host: str = "127.0.0.1"
    port: int = 8000
    reload: bool = False  # 仅本地开发调试用；backend/run.py 读取
    # CORS 允许来源（逗号分隔）。部署到非本机访问时需加入实际来源
    cors_origins: str = "http://127.0.0.1:8000,http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
