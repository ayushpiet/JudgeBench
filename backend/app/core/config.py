from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "JudgeBench"
    ENVIRONMENT: str = "development"
    DATABASE_URL: str = "sqlite:///./judgebench.db"

    # Judge configuration
    JUDGE_PROVIDER: str = "mock"
    JUDGE_MODEL: str = "gpt-4o"
    JUDGE_API_KEY: Optional[str] = None
    JUDGE_TEMPERATURE: float = 0.0
    JUDGE_MAX_TOKENS: int = 1024
    JUDGE_BASE_URL: Optional[str] = None

    # Generator configuration
    GENERATOR_PROVIDER: str = "mock"
    GENERATOR_MODEL: str = "gpt-4o"
    GENERATOR_API_KEY: Optional[str] = None
    GENERATOR_TEMPERATURE: float = 0.7
    GENERATOR_MAX_TOKENS: int = 1024
    GENERATOR_BASE_URL: Optional[str] = None

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()
