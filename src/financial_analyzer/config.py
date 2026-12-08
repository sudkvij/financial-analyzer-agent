"""
Runtime configuration, loaded from environment variables (or a local .env).

In the cloud, set these from your secret manager / service config; never bake
them into the image. Missing required keys fail fast at startup.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Secrets (required) -------------------------------------------------
    openai_api_key: SecretStr
    financial_modeling_prep_api_key: SecretStr

    # --- Environment --------------------------------------------------------
    environment: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True

    # --- LLM ----------------------------------------------------------------
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.0
    llm_timeout_s: float = Field(60.0, gt=0)
    llm_max_retries: int = Field(3, ge=0)

    # --- Data source --------------------------------------------------------
    ratios_start_date: str = "2022-01-01"
    fmp_max_attempts: int = Field(3, ge=1)

    # --- Workflow -----------------------------------------------------------
    # Four agents x ~3 iterations each, plus headroom for one revision round.
    max_iterations: int = Field(60, ge=10)
    analysis_timeout_s: float = Field(300.0, gt=0)
    max_concurrency: int = Field(3, ge=1)
    enable_evaluator: bool = False
    max_revisions: int = Field(1, ge=0)

    # --- API service --------------------------------------------------------
    # Comma-separated list of accepted X-API-Key values. Required in prod.
    api_keys: SecretStr = SecretStr("")
    max_pending_jobs: int = Field(50, ge=1)
    job_ttl_s: int = Field(3600, ge=60)

    @property
    def api_key_set(self) -> frozenset[str]:
        raw = self.api_keys.get_secret_value()
        return frozenset(k.strip() for k in raw.split(",") if k.strip())

    @model_validator(mode="after")
    def _require_auth_in_prod(self) -> Settings:
        if self.environment == "prod" and not self.api_key_set:
            raise ValueError("API_KEYS must be set when ENVIRONMENT=prod")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
