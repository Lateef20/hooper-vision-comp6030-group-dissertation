from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Add extra origins as a comma-separated string in .env, e.g.:
    #   CORS_ORIGINS=http://localhost:5173,https://myapp.example.com
    cors_origins: list[str] = ["http://localhost:5173"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
