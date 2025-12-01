# anpr_service.py
import cv2
import easyocr
import numpy as np

# نحمّل الـ OCR مرة واحدة بس (أحسن للأداء)
# لو اللوحات عندك عربي/إنجليزي خليه ['en', 'ar']
reader = easyocr.Reader(['en', 'ar'], gpu=False)


def recognize_plate_from_image(image_path: str) -> str:
    """
    تقرأ الصورة من المسار وتطلّع نص اللوحة قدر الإمكان
    """
    # اقرأ الصورة
    img = cv2.imread(image_path)

    if img is None:
        # الصورة مش موجودة/مش متقراة
        return ""

    # تحويل لرمادي لتحسين القراءة
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ممكن شوية threshold خفيف (اختياري)
    # _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # قراءة النص من الصورة
    results = reader.readtext(gray)

    if not results:
        return ""

    # results = [ [bbox, text, confidence], ... ]
    best_text = ""
    best_conf = 0.0

    for (bbox, text, conf) in results:
        # فلتر الحاجات اللى ثقتها ضعيفة
        if conf > best_conf:
            best_conf = conf
            best_text = text

    # تنظيف بسيط للنص
    best_text = best_text.strip()
    # في اللوحات بنشيل المسافات غالبًا
    best_text = best_text.replace(" ", "")

    return best_text
