from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables / .env file."""

    # Paths
    policies_dir: Path = field(default_factory=lambda: Path(os.getenv("POLICIES_DIR", PROJECT_ROOT / "policies")))

    # LLM provider configuration (auto-detected if LLM_PROVIDER is unset)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "").strip().lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip())
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    )
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip())
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1").strip())
    request_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "60")))

    # Retrieval configuration
    chunk_max_chars: int = field(default_factory=lambda: int(os.getenv("CHUNK_MAX_CHARS", "900")))
    chunk_overlap_chars: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_CHARS", "150")))
    top_k: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "6")))
    max_history_turns: int = field(default_factory=lambda: int(os.getenv("MAX_HISTORY_TURNS", "6")))

    def resolve_provider(self) -> str:
        """Return the active LLM provider name, or empty string if none is configured."""
        if self.llm_provider:
            return self.llm_provider
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        if self.groq_api_key:
            return "groq"
        return ""

    def active_model_name(self) -> str:
        provider = self.resolve_provider()
        if provider == "gemini":
            return self.gemini_model
        if provider == "openai":
            return self.openai_model
        if provider == "groq":
            return self.groq_model
        if provider == "ollama":
            return self.ollama_model
        return "not configured"

    def is_llm_configured(self) -> bool:
        provider = self.resolve_provider()
        if provider == "gemini":
            return bool(self.gemini_api_key)
        if provider == "openai":
            return bool(self.openai_api_key)
        if provider == "groq":
            return bool(self.groq_api_key)
        if provider == "ollama":
            return True
        return False


def load_settings() -> Settings:
    """Reload .env (if changed) and return fresh Settings."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return Settings()
