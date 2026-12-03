from typing import Literal

from pydantic_settings import BaseSettings,SettingsConfigDict

class Settings(BaseSettings):
    database_url: str
    supadata_api_key: str

    supadata_model: Literal[
        "native",
        "auto",
        "generate"
    ] = "native"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()