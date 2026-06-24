"""
Centralized application configuration.

All settings are loaded from environment variables (or a .env file in the
project root) using pydantic-settings. This keeps secrets like API keys
out of source code.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-4-6"

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "agentflow"

    app_host: str = "0.0.0.0"
    app_port: int = 8000

    max_plan_steps: int = 8
    llm_max_tokens: int = 1500

    # Reliability
    llm_max_retries: int = 4
    llm_retry_base_delay: float = 1.5

    # Step quality control
    max_step_attempts: int = 3
    enable_critic: bool = True
    critic_min_score: int = 6  # out of 10

    # Tool use
    enable_tools: bool = True
    max_tool_iterations: int = 6


settings = Settings()
