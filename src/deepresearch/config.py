"""Configuration loader for DeepResearch Multi-Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field


def load_dotenv_file(env_path: str | Path = ".env") -> None:
    """Load key=value pairs from .env if present without overriding existing env vars."""
    p = Path(env_path)
    if not p.exists():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class LLMConfig(BaseModel):
    provider: Literal["mock", "openai_compatible"] = "mock"
    base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    strong_model: str = "deepseek-chat"
    fast_model: str = "deepseek-chat"
    strong_base_url: str | None = None
    strong_api_key_env: str | None = None
    fast_base_url: str | None = None
    fast_api_key_env: str | None = None
    red_model: str | None = None
    red_base_url: str | None = None
    red_api_key_env: str | None = None
    blue_model: str | None = None
    blue_base_url: str | None = None
    blue_api_key_env: str | None = None
    temperature: float = 0.2
    timeout_seconds: float = 60.0


class SearchConfig(BaseModel):
    backend: Literal["local_bm25", "wikipedia", "arxiv", "multi", "tavily"] = "local_bm25"
    corpus_path: str = "data/sample_corpus.jsonl"
    top_k: int = 4
    timeout_seconds: float = 15.0


class RetrievalConfig(BaseModel):
    embedding_provider: Literal["hash", "dashscope"] = "hash"
    embedding_model: str = "qwen3.7-text-embedding-flash"
    rerank_provider: Literal["none", "dashscope"] = "none"
    rerank_model: str = "qwen3.7-text-rerank"
    api_key_env: str = "QWEN_API_KEY"


class OrchestratorConfig(BaseModel):
    max_concurrency: int = 3
    task_timeout_seconds: float = 45.0
    global_timeout_seconds: float = 300.0
    max_replan_rounds: int = 2
    max_red_blue_rounds: int = 2
    min_citation_support_rate: float = 0.80
    enable_semantic_verify: bool = True


class MemoryConfig(BaseModel):
    db_path: str = "outputs/shared_memory.db"
    dedup_similarity_threshold: float = 0.85


class CompressorConfig(BaseModel):
    enabled: bool = True
    l1_top_k: int = 8
    l2_top_sentences: int = 5
    max_context_chars: int = 6000


class AppConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    compressor: CompressorConfig = Field(default_factory=CompressorConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load .env and YAML configuration or return defaults."""
    load_dotenv_file()
    if path is None:
        return AppConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig.model_validate(raw)
