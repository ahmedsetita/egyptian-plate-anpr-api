import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

# دوال الموديل من main.py (نفس اللي شغّالة دلوقتي بنسبة 99%)
from main import load_models, detect_and_crop_plate, ocr_plate

# اتصال الداتابيز من db.py
from db import SessionLocal, PlateLog, init_db

app = FastAPI()

# تحميل الموديلات مرة واحدة عند تشغيل السيرفر
det_model, ocr_model = load_models()

# تهيئة الداتابيز (إنشاء الجدول لو مش موجود)
init_db()


@app.post("/recognize-plate")
async def recognize_plate(file: UploadFile = File(...)):
    """
    يستقبل صورة عربية (ملف) → يرجّع رقم اللوحة + يحفظ القراءة في الداتابيز
    """
    try:
        # نقرأ البايتات ونحوّلها لصورة OpenCV
        image_bytes = await file.read()
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            return JSONResponse(
                status_code=400,
                content={"success": False, "message": "لم يمكن قراءة الصورة"},
            )

        # 1) نكشف اللوحة ونقصّها
        plate_crop, bbox = detect_and_crop_plate(det_model, img)
        if plate_crop is None:
            return {
                "success": False,
                "message": "لم يتم العثور على لوحة في الصورة",
            }

        # 2) نعمل OCR على اللوحة
        plate_text = ocr_plate(ocr_model, plate_crop)

        # 3) نخزن النتيجة في الداتابيز
        db = SessionLocal()
        try:
            log = PlateLog(
                plate=plate_text or "",
                image_name=file.filename,
            )
            db.add(log)
            db.commit()
            db.refresh(log)
        finally:
            db.close()

        # 4) نرجّع الرد كـ JSON
        return {
            "success": True if plate_text else False,
            "plate": plate_text,
            "bbox": {
                "x1": int(bbox[0]),
                "y1": int(bbox[1]),
                "x2": int(bbox[2]),
                "y2": int(bbox[3]),
            },
        }

    except Exception as e:
        # لو حصل أي خطأ غير متوقع
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": f"Server error: {str(e)}"},
        )


@app.get("/logs")
def get_logs(limit: int = 10):
    """
    يرجع آخر شوية قراءات من جدول plates_logs
    عشان تتأكد إن الداتابيز شغالة
    """
    db = SessionLocal()
    try:
        logs = (
            db.query(PlateLog)
            .order_by(PlateLog.id.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": log.id,
                "plate": log.plate,
                "image_name": log.image_name,
                "created_at": log.created_at.isoformat() if log.created_at else None,
            }
            for log in logs
        ]
    finally:
        db.close()
