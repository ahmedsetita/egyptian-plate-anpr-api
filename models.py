# models.py
from sqlalchemy import Column, Integer, String, DateTime
from datetime import datetime
from dp import Base


class Plate(Base):
    __tablename__ = "plates"

    id = Column(Integer, primary_key=True, index=True)
    plate_text = Column(String, index=True, nullable=False)
    image_filename = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
