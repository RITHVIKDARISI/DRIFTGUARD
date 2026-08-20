"""
Main FastAPI Application Entry Point for DriftGuard.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from driftguard.api.routes import router

app = FastAPI(
    title="DRIFTGUARD API",
    description="Predictive Data Drift Intelligence Framework REST API",
    version="2.0.0"
)

# Enable CORS for React frontend dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/")
def root():
    return {
        "service": "DRIFTGUARD Predictive Data Drift Intelligence Framework",
        "status": "ONLINE",
        "docs_url": "/docs"
    }
