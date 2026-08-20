"""
Database Initialization & Seeding Script for DriftGuard v2.0 PostgreSQL Database.
"""

from driftguard.db.database import engine, Base, SessionLocal
from driftguard.db.models import (
    DomainDatasetRecord,
    DriftEventRecord,
    PdriCalibrationRecord,
    EconomicMitigationRecord,
    SlaViolationRecord
)

def init_and_seed_db():
    print("[DB Init] Creating database tables...")
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        # Check if already seeded
        existing = db.query(DomainDatasetRecord).first()
        if existing:
            print("[DB Init] Database already contains domain dataset records. Skipping seed.")
            return

        print("[DB Init] Seeding PostgreSQL database with domain datasets...")

        domains_seed = [
            {
                "domain": "Finance",
                "baseline_sample_count": 3000,
                "drifted_sample_count": 3000,
                "drift_detected": True,
                "num_drifting_features": 6,
                "mean_ks": 0.339,
                "mean_psi": 0.526,
                "mmd": 0.296,
                "wasserstein": 1.033
            },
            {
                "domain": "Fraud",
                "baseline_sample_count": 3000,
                "drifted_sample_count": 3000,
                "drift_detected": True,
                "num_drifting_features": 5,
                "mean_ks": 0.412,
                "mean_psi": 0.618,
                "mmd": 0.345,
                "wasserstein": 1.250
            },
            {
                "domain": "Healthcare",
                "baseline_sample_count": 3000,
                "drifted_sample_count": 3000,
                "drift_detected": True,
                "num_drifting_features": 3,
                "mean_ks": 0.215,
                "mean_psi": 0.312,
                "mmd": 0.180,
                "wasserstein": 0.640
            },
            {
                "domain": "Transportation",
                "baseline_sample_count": 3000,
                "drifted_sample_count": 3000,
                "drift_detected": False,
                "num_drifting_features": 0,
                "mean_ks": 0.042,
                "mean_psi": 0.055,
                "mmd": 0.021,
                "wasserstein": 0.110
            }
        ]

        for d in domains_seed:
            rec = DomainDatasetRecord(**d)
            db.add(rec)

        # Seed calibration logs
        calib_seed = PdriCalibrationRecord(
            domain="Finance",
            model_version="v2.0.4-prod",
            weights_json=[0.15, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10],
            calibration_mode="Asynchronous Ground Truth Feedback"
        )
        db.add(calib_seed)

        # Seed economic mitigation
        econ_seed = EconomicMitigationRecord(
            domain="Finance",
            cost_miss=25000.0,
            cost_alert=2500.0,
            should_mitigate=True,
            net_economic_benefit=10500.0,
            reasoning="PDRI risk (58.4%) x Cost_miss ($25,000) = $14,600 > Cost_alert ($2,500)."
        )
        db.add(econ_seed)

        db.commit()
        print("[DB Init] Database seeding complete!")
    except Exception as e:
        db.rollback()
        print(f"[DB Init] Error during database seeding: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    init_and_seed_db()
