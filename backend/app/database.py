from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.storage import DATA_DIR

# Shared SQLite database
DATABASE_PATH = DATA_DIR / "nightfield.db"
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)

Base = declarative_base()


def init_db():
    from app.models.history import DetectionHistory

    Base.metadata.create_all(bind=engine)
    print(f"[Nightfield DB] Initialized: {DATABASE_PATH}")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
