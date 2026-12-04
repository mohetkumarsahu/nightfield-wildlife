import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.api.history_routes import router as history_router
from app.database import init_db


# ======================================================
# APPLICATION LIFECYCLE
# ======================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\n[NIGHTFIELD] Starting backend...")

    # Initialize persistent history database
    init_db()

    print("[NIGHTFIELD] Database initialized")
    print("[NIGHTFIELD] Backend ready\n")

    yield

    print("\n[NIGHTFIELD] Backend shutting down...")


# ======================================================
# FASTAPI APPLICATION
# ======================================================

app = FastAPI(
    title="Nightfield - Thermal Wildlife Watch",
    description=(
        "AI-powered wildlife detection, tracking, "
        "thermal monitoring, and agricultural protection."
    ),
    version="0.7.0",
    lifespan=lifespan
)


# ======================================================
# CORS
# ======================================================

local_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

configured_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys(local_origins + configured_origins)),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================
# ROUTERS
# ======================================================

app.include_router(
    router,
    prefix="/api"
)

app.include_router(
    history_router,
    prefix="/api"
)


# ======================================================
# ROOT
# ======================================================

@app.get("/")
def root():

    return {
        "project": "Nightfield",
        "description": "Thermal Wildlife Watch",
        "version": "0.7.0",
        "status": "running",
        "docs": "/docs"
    }


# ======================================================
# HEALTH
# ======================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "Nightfield"
    }