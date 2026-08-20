"""
SQLAlchemy Database Engine & Session Management for DriftGuard v2.0.
Supports PostgreSQL with local SQLite fallback for seamless execution.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# Primary PostgreSQL URL (or environment override)
POSTGRES_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/driftguard_db")
SQLITE_FALLBACK_URL = "sqlite:///./driftguard.db"

Base = declarative_base()

def get_engine():
    """Tries connecting to PostgreSQL; falls back to SQLite if PostgreSQL is unavailable."""
    try:
        engine = create_engine(POSTGRES_URL, pool_pre_ping=True)
        # Test connection
        with engine.connect() as conn:
            pass
        print(f"[DB Engine] Connected successfully to PostgreSQL: {POSTGRES_URL}")
        return engine
    except Exception as e:
        print(f"[DB Engine] PostgreSQL connection failed ({e}). Falling back to SQLite database.")
        engine = create_engine(SQLITE_FALLBACK_URL, connect_args={"check_same_thread": False})
        return engine

engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """FastAPI Dependency for database session injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
