def ocr_plate(ocr_model, plate_bgr):
    """
    تاخد crop للوحة (BGR) وترجع نص النمرة كـ string
    مع تحويل أسماء الحروف (noon, waw, yaa) لعربي
    وتقسيم حروف لوحدها وأرقام لوحدها
    """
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
        "alef": "ا",
        "baa": "ب",
        "taa": "ت",
        "thaa": "ث",
        "jeem": "ج",
        "haa": "ح",
        "khaa": "خ",
        "dal": "د",
        "thal": "ذ",
        "raa": "ر",
        "zaay": "ز",
        "seen": "س",
        "sheen": "ش",
        "saad": "ص",
        "daad": "ض",
        "taa2": "ط",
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
        # لو فيه labels تانية في الداتاسيت بتاعك ضيفها هنا بنفس الشكل
    }

    letters = []
    digits = []

    for lbl in raw_labels:
        if lbl.isdigit():
            digits.append(lbl)
        else:
            # حرف: نحاول نحوله للعربي
            arabic_char = LETTER_MAP.get(lbl, lbl)
            letters.append(arabic_char)

    # نكوّن النتيجة النهائية:
    # مثال: ["noon","waw","yaa"] + ["1","5","8"] → "نوي 158"
    letters_text = "".join(letters)
    digits_text = "".join(digits)

    if letters_text and digits_text:
        plate_text = f"{letters_text} {digits_text}"
    else:
        plate_text = letters_text + digits_text

    return plate_text
