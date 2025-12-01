# anpr_core.py
from ultralytics import YOLO
import easyocr
import cv2
import numpy as np

# ---- إعدادات عامة ----
PLATE_MODEL_PATH = "best.pt"  # اسم ملف الموديل بتاع اللوحة
ALLOWLIST = "ءاأإآبتثجحخدذرزسشصضطظعغفقكلمنهويمصرطب٠١٢٣٤٥٦٧٨٩0123456789EGYPT"

# نحمل الموديل مرة واحدة بس في أول تشغيل السيرفر
print("✅ [anpr_core] Loading YOLO model...")
plate_model = YOLO(PLATE_MODEL_PATH)

print("✅ [anpr_core] Loading EasyOCR reader...")
ocr_reader = easyocr.Reader(['ar', 'en'], gpu=False)


def normalize_digits_to_en(text: str) -> str:
    arabic_digits = "٠١٢٣٤٥٦٧٨٩"
    english_digits = "0123456789"
    table = str.maketrans(arabic_digits, english_digits)
    return text.translate(table)


def _extract_best_plate(all_results, conf_thresh=0.3):
    """
    تستقبل نتايج EasyOCR (list of (bbox, text, conf))
    وترجع أفضل:
        - letters_ar
        - numbers_en
        - country (مثلاً: "مصر" أو "EGYPT")
    """
    candidates_nums = []
    candidates_letters = []
    country = None

    for (bbox, text, conf) in all_results:
        if not text:
            continue
        text = text.strip()
        if not text or conf < conf_thresh:
            continue

        # اكتشاف الدولة
        if "مصر" in text:
            country = "مصر"
            continue
        if "EGYPT" in text.upper():
            country = "EGYPT"
            continue

        clean = text.replace(" ", "")
        normalized = normalize_digits_to_en(clean)

        digits = "".join(ch for ch in normalized if ch.isdigit())
        letters = "".join(ch for ch in clean if not ch.isdigit())

        if len(digits) >= 2:
            candidates_nums.append((digits, conf))

        if len(letters) >= 1:
            candidates_letters.append((letters, conf))

    def _best(cands):
        if not cands:
            return ""
        # أعلى ثقة + أطول نص
        cands.sort(key=lambda x: (x[1], len(x[0])), reverse=True)
        return cands[0][0]

    numbers_en = _best(candidates_nums)
    letters_ar = _best(candidates_letters)

    return letters_ar, numbers_en, country


def recognize_plate_from_image_bytes(image_bytes: bytes) -> dict:
    """
    الدالة اللي هنناديها من الـ API:
    - تاخد bytes بتوع الصورة
    - ترجع dict فيها معلومات اللوحة
    """

    # حوّل bytes لصورة OpenCV
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None or img.size == 0:
        return {
            "success": False,
            "error": "مش قادر أفك الصورة",
        }

    h, w = img.shape[:2]

    # ---- 1) كشف اللوحة بـ YOLO ----
    results = plate_model.predict(img, conf=0.4, imgsz=640, verbose=False)
    r = results[0]

    if len(r.boxes) == 0:
        return {
            "success": False,
            "error": "مفيش لوحة متكشفة في الصورة",
        }

    # ناخد أكبر بوكس (أقرب واحدة إنها اللوحة)
    boxes_xyxy = r.boxes.xyxy.cpu().numpy()
    areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    best_idx = int(areas.argmax())
    x1, y1, x2, y2 = boxes_xyxy[best_idx].astype(int)

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    plate_crop = img[y1:y2, x1:x2].copy()
    if plate_crop.size == 0:
        return {
            "success": False,
            "error": "القصّة بتاعة اللوحة طلعت فاضية",
        }

    # ---- 2) Preprocessing بسيط للـ OCR ----
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ---- 3) OCR على اللوحة الخام + المعالجة ----
    raw_results = ocr_reader.readtext(plate_crop, allowlist=ALLOWLIST, detail=1)
    pre_results = ocr_reader.readtext(th, allowlist=ALLOWLIST, detail=1)

    all_results = raw_results + pre_results

    # ---- 4) نختار أحسن أرقام وحروف ----
    letters_ar, numbers_en, country = _extract_best_plate(all_results)

    parts = []
    if country:
        parts.append(country)
    if letters_ar:
        parts.append(letters_ar)
    if numbers_en:
        parts.append(numbers_en)

    plate_full = " - ".join(parts) if parts else ""

    return {
        "success": True,
        "plate_full": plate_full,
        "letters_ar": letters_ar,
        "numbers_en": numbers_en,
        "country": country or "",
        "debug": {
            "ocr_results": [
                {"text": t, "conf": float(c)}
                for (_, t, c) in all_results
            ]
        },
    }
