from db import SessionLocal, PlateLog

db = SessionLocal()
try:
    logs = db.query(PlateLog).all()
    for log in logs:
        print(log.id, log.plate, log.image_name, log.created_at)
finally:
    db.close()
