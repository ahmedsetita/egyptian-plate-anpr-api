# schemas.py
from datetime import datetime
from pydantic import BaseModel, ConfigDict


class PlateBase(BaseModel):
    plate_text: str
    image_filename: str


class PlateCreate(PlateBase):
    pass


class PlateRead(PlateBase):
    id: int
    created_at: datetime

    # عشان Pydantic v2 بدل orm_mode
    model_config = ConfigDict(from_attributes=True)
