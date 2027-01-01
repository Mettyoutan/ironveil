"""Typed environment configuration for IronVeil."""

from __future__ import annotations

from functools import lru_cache
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ironveil.guardrails.prompt_injection import (
    DEFAULT_PROMPT_INJECTION_MODEL_ID,
    DEFAULT_PROMPT_INJECTION_THRESHOLD,
)
from ironveil.privacy import NerOnnxBackend
from ironveil.privacy.ner_onnx import DEFAULT_GLINER_MODEL_ID
from ironveil.privacy.ner_token_onnx import DEFAULT_TOKEN_NER_MODEL_ID


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    database_url: SecretStr = SecretStr("postgresql://ironveil:ironveil@localhost:5432/ironveil")
    redis_url: str = "redis://localhost:6379/0"
    vault_ttl_seconds: int = 120
    readiness_timeout_seconds: float = 2.0

    upstream_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    upstream_api_key: SecretStr = SecretStr("")
    upstream_timeout_seconds: float = 60.0

    privacy_timeout_seconds: float = 5.0
    budget_timeout_seconds: float = Field(default=2.0, gt=0.0)

    ner_onnx_enabled: bool = False
    ner_onnx_backend: NerOnnxBackend = "token_classification"
    ner_onnx_model_id: str = DEFAULT_TOKEN_NER_MODEL_ID
    ner_onnx_model_path: str | None = None
    ner_onnx_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    inspector_enabled: bool = False

    prompt_injection_enabled: bool = False
    prompt_injection_model_id: str = DEFAULT_PROMPT_INJECTION_MODEL_ID
    prompt_injection_model_path: str | None = None
    prompt_injection_threshold: float = Field(
        default=DEFAULT_PROMPT_INJECTION_THRESHOLD,
        ge=0.0,
        le=1.0,
    )
    prompt_injection_timeout_seconds: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def _align_ner_default_model_id(self) -> Self:
        if self.ner_onnx_backend == "gliner" and "ner_onnx_model_id" not in self.model_fields_set:
            self.ner_onnx_model_id = DEFAULT_GLINER_MODEL_ID
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings loaded from env/.env."""
    return Settings()
