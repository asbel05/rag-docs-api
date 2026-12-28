import os

os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql://test:test@localhost:5433/test_db",
)
