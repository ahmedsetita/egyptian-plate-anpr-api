import os
import cv2
import numpy as np
from ultralytics import YOLO

# أسماء الملفات
DETECT_MODEL_PATH = "detect.pt"   # موديل كشف اللوحة
OCR_MODEL_PATH = "ocr.pt"         # موديل الـ OCR
IMAGE_CANDIDATES = ["car.jpg", "car.png", "car.jpeg", "car.JPG", "car.PNG", "car.JPEG"]


def find_image_path():
    """يدوّر على صورة العربية باسم car.* في نفس الفولدر"""
    for name in IMAGE_CANDIDATES:
        if os.path.exists(name):
            return name
    return None


def load_models():
    """تحميل الموديلين detect و ocr"""
    if not os.path.exists(DETECT_MODEL_PATH):
        raise FileNotFoundError(f"لم يتم العثور على ملف الموديل: {DETECT_MODEL_PATH}")

    if not os.path.exists(OCR_MODEL_PATH):
        raise FileNotFoundError(f"لم يتم العثور على ملف الموديل: {OCR_MODEL_PATH}")

    print("📦 Loading detect model...")
    det_model = YOLO(DETECT_MODEL_PATH)

    print("📦 Loading OCR model...")
    ocr_model = YOLO(OCR_MODEL_PATH)

    return det_model, ocr_model


def detect_and_crop_plate(det_model, image_bgr):
    """
    تاخد صورة كاملة للعربية (BGR) وترجع:
      - crop للوحة
      - bbox (x1, y1, x2, y2)
    بتركّز على كلاس 'car plate' فقط
    """
    h_img, w_img = image_bgr.shape[:2]

    results = det_model(image_bgr)[0]

    if len(results.boxes) == 0:
        print("❌ لم يتم العثور على أي بوكس من الموديل detect")
        return None, None

    boxes = results.boxes.data.cpu().numpy()  # [x1,y1,x2,y2,conf,cls]
    names = results.names                     # dict: id -> label

    # نجيب ID الكلاس الخاص بـ car plate (أو plate / license_plate لو اسمها مختلف)
    plate_class_ids = [
        cls_id for cls_id, label in names.items()
        if label.lower() in ["car plate", "car_plate", "plate", "license_plate", "license plate"]
    ]

    if not plate_class_ids:
        print("⚠️ لم نجد كلاس اسمه 'car plate' في الموديل. الأسماء المتاحة:", names)
        # fallback: ناخد أعلى كونفيدنس لأي كلاس
        x1, y1, x2, y2, conf, cls_id = max(boxes, key=lambda b: b[4])
    else:
        # نفلتر البوكسات لكلاس اللوحة فقط
        plate_boxes = [b for b in boxes if int(b[5]) in plate_class_ids]
        if not plate_boxes:
            print("❌ لم يتم العثور على أي بوكس من كلاس 'car plate'")
            return None, None
        x1, y1, x2, y2, conf, cls_id = max(plate_boxes, key=lambda b: b[4])

    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

    # نزوّد margin حوالي اللوحة (15% من العرض والارتفاع)
    w_box = x2 - x1
    h_box = y2 - y1
    margin_x = int(w_box * 0.15)
    margin_y = int(h_box * 0.15)

    x1 -= margin_x
    y1 -= margin_y
    x2 += margin_x
    y2 += margin_y

    # نضمن إن البوكس جوه حدود الصورة
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w_img, x2)
    y2 = min(h_img, y2)

    if x2 <= x1 or y2 <= y1:
        print("❌ البوكس الناتج مش صالح (أبعاد غير منطقية بعد إضافة المارجن)")
        return None, None

    plate_crop = image_bgr[y1:y2, x1:x2]
    if plate_crop.size == 0:
        print("❌ crop الناتج فاضي بعد القص")
        return None, None

    cv2.imwrite("plate_crop.jpg", plate_crop)
    print("✅ تم حفظ اللوحة المقتطعة في ملف: plate_crop.jpg")

    return plate_crop, (x1, y1, x2, y2)


def ocr_plate(ocr_model, plate_bgr):
    """
    تاخد crop للوحة (BGR) وترجع نص النمرة كـ string
    مع تحويل أسماء الحروف (noon, waw, yaa) لعربي
    وتقسيم حروف لوحدها وأرقام لوحدها
    """
    print("🔎 ocr_plate() called")

    # Resize عشان الـ OCR يبقى ثابت
    plate_h, plate_w = plate_bgr.shape[:2]
    target_w = 640
    target_h = int(plate_h * (target_w / plate_w))
    plate_resized = cv2.resize(plate_bgr, (target_w, target_h))

    results = ocr_model(plate_resized, conf=0.1)[0]

    if len(results.boxes) == 0:
        print("❌ لم يتم التعرف على أي حروف/أرقام داخل اللوحة")
        cv2.imwrite("plate_for_ocr.jpg", plate_resized)
        print("📷 تم حفظ الصورة المستخدمة للـ OCR في: plate_for_ocr.jpg عشان تراجعها")
        return ""

    preds = results.boxes.data.cpu().numpy()  # [x1,y1,x2,y2,conf,cls]
    names = results.names                     # dict: id -> label

    chars = []
    for x1, y1, x2, y2, conf, cls_id in preds:
        x_center = (x1 + x2) / 2
        label = names[int(cls_id)]
        chars.append((x_center, label))

    # نرتب من الشمال لليمين
    chars_sorted = sorted(chars, key=lambda c: c[0])
    raw_labels = [lbl for _, lbl in chars_sorted]

    print("📜 raw labels sequence:", raw_labels)

    # ماب من أسماء الحروف للغة العربية
    LETTER_MAP = {
        "alif": "ا",
        "baa": "ب",
        "taa": "ت",
        "thaa": "ث",
        "jeem": "ج",
        "Haa": "ح",
        "khaa": "خ",
        "daal": "د",
        "thal": "ذ",
        "raa": "ر",
        "zaay": "ز",
        "seen": "س",
        "sheen": "ش",
        "saad": "ص",
        "daad": "ض",
        "Taa": "ط",
        "thaa2": "ظ",
        "ain": "ع",
        "ghain": "غ",
        "faa": "ف",
        "qaaf": "ق",
        "kaaf": "ك",
        "laam": "ل",
        "meem": "م",
        "noon": "ن",
        "waw": "و",
        "yaa": "ي",
        "haa": "ه" ,
    }

    letters = []
    digits = []

    for lbl in raw_labels:
        if lbl.isdigit():
            digits.append(lbl)
        else:
            arabic_char = LETTER_MAP.get(lbl, lbl)
            letters.append(arabic_char)

    letters_text = "".join(letters)
    digits_text = "".join(digits)

    if letters_text and digits_text:
        plate_text = f"{letters_text} {digits_text}"
    else:
        plate_text = letters_text + digits_text

    return plate_text


def main():
    # 1) نلاقي الصورة
    img_path = find_image_path()
    if img_path is None:
        print("❌ مش لاقي car.jpg أو car.png أو car.jpeg في نفس الفولدر.")
        return

    print(f"📷 الصورة المستخدمة: {img_path}")

    # 2) نقرأ الصورة
    img = cv2.imread(img_path)
    if img is None:
        print("❌ حصلت مشكلة في قراءة الصورة، اتأكد من الاسم والصيغة.")
        return

    # 3) نحمّل الموديلات
    det_model, ocr_model = load_models()

    # 4) نكشف اللوحة ونقصّها
    plate_crop, bbox = detect_and_crop_plate(det_model, img)
    if plate_crop is None:
        return

    # 5) نعمل OCR على اللوحة المقتطعة
    plate_text = ocr_plate(ocr_model, plate_crop)

    print("\n========================")
    print("📌 Bounding Box:", bbox)
    print("🔢 رقم اللوحة المتوقع:", plate_text if plate_text else "[لم يتم التعرف]")
    print("========================\n")


if __name__ == "__main__":
    main()
