"""
DriftGuard v2.0 - One-Command Full Platform Launcher
Launches FastAPI backend server on http://localhost:8000
"""

import sys
import uvicorn
from driftguard.api.app import app

def main():
    print("==========================================================================")
    print("  DRIFTGUARD - Predictive Data Drift Intelligence Framework")
    print("==========================================================================")
    print("  FastAPI Backend Running at: http://localhost:8000")
    print("  Interactive Swagger Docs:   http://localhost:8000/docs")
    print("  React Dashboard URL:        http://localhost:3000 (after npm run dev)")
    print("==========================================================================\n")

    uvicorn.run("driftguard.api.app:app", host="127.0.0.1", port=8000, reload=False)

if __name__ == "__main__":
    main()
