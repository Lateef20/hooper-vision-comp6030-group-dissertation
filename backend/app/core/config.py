from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Comma-separated in .env, e.g.:
    #   CORS_ORIGINS=http://localhost:5173,https://myapp.example.com
    cors_origins: list[str] = ["http://localhost:5173"]

    # Cloudflare R2 — leave blank to fall back to local disk storage
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = ""
    r2_public_url: str = ""  # e.g. https://pub-xxxxxxxxxxxx.r2.dev

    # How long processed videos are kept before automatic deletion
    video_ttl_days: int = 7


    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_list_delimiter=",",  # allows CORS_ORIGINS=url1,url2 instead of JSON
    )


settings = Settings()
