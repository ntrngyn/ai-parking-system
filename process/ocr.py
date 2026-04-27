import os
import cv2
import numpy as np
import re
import easyocr
from ultralytics import YOLO

# =============================================================================
# CẤU HÌNH (SỬA ĐƯỜNG DẪN TẠI ĐÂY)
# =============================================================================
IMAGE_PATH = "experiment_data/0000_05696_b.jpg"  # Ảnh gốc chứa cả xe
MODEL_PATH = "models/license_plate_detector.pt"     # Model YOLO
OUTPUT_DIR = "debug_easyocr"                  # Thư mục xuất kết quả

# Tạo thư mục output nếu chưa có
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# =============================================================================
# 1. HÀM LOGIC HẬU XỬ LÝ (GIỐNG APP CHÍNH)
# =============================================================================
def smart_process_plate(raw_text):
    """Logic sửa lỗi chuyên dụng cho xe máy"""
    cleaned_text = re.sub(r'[^A-Z0-9\-\.]', '', raw_text).upper()
    chars = list(cleaned_text)
    
    dict_char_to_num = {'B': '8', 'I': '1', 'O': '0', 'Q': '0', 'S': '5', 'Z': '2', 'A': '4', 'G': '6'}
    dict_num_to_char = {'8': 'B', '5': 'S', '0': 'D', '1': 'I', '2': 'Z', '4': 'A', '6': 'G'}
    
    # 1. Mã tỉnh (2 ký tự đầu) -> SỐ
    if len(chars) >= 2:
        for i in [0, 1]:
            if chars[i] in dict_char_to_num: chars[i] = dict_char_to_num[chars[i]]

    # 2. Dấu phân cách (Ký tự thứ 3)
    if len(chars) > 2:
        if chars[2] == '.': chars[2] = '-' 
        elif chars[2] != '-': chars.insert(2, '-') 

    # 3. Series (Sau dấu gạch)
    if len(chars) > 3 and chars[3] in dict_num_to_char:
        chars[3] = dict_num_to_char[chars[3]] 
    if len(chars) > 4 and chars[4] in dict_char_to_num:
        chars[4] = dict_char_to_num[chars[4]] 

    # 4. Phần số cuối -> SỐ
    for i in range(5, len(chars)):
        if chars[i] != '.' and chars[i] in dict_char_to_num:
            chars[i] = dict_char_to_num[chars[i]]

    return "".join(chars)

# =============================================================================
# 2. QUY TRÌNH DEBUG TOÀN DIỆN
# =============================================================================
def run_full_debug(image_path, lp_detector, ocr_reader):
    print(f"--- Đang xử lý ảnh: {image_path} ---")
    
    # BƯỚC 0: ĐỌC ẢNH GỐC
    original_img = cv2.imread(image_path)
    if original_img is None:
        print("Lỗi: Không đọc được ảnh đầu vào!")
        return

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 1: YOLO DETECT (TÌM VỊ TRÍ)
    # -------------------------------------------------------------------------
    print("1. Chạy YOLO detect...")
    lp_results = lp_detector(original_img, conf=0.35, verbose=False)
    
    if not lp_results[0].boxes:
        print("-> YOLO không tìm thấy biển số nào!")
        return

    # Lấy box tốt nhất
    best_box = max(lp_results[0].boxes, key=lambda box: box.conf)
    x1, y1, x2, y2 = map(int, best_box.xyxy[0])
    conf = float(best_box.conf)

    # [DEBUG ẢNH 1] Vẽ khung lên ảnh gốc
    debug_img_1 = original_img.copy()
    cv2.rectangle(debug_img_1, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(debug_img_1, f"Plate Conf: {conf:.2f}", (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    path_1 = f"{OUTPUT_DIR}/1_YOLO_Full_View.jpg"
    cv2.imwrite(path_1, debug_img_1)
    print(f"   -> Đã lưu: {path_1}")

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 2: CẮT ẢNH (CROPPING - NO PADDING)
    # -------------------------------------------------------------------------
    # Lưu ý: Cắt đúng tọa độ YOLO, không cộng trừ thêm bớt (No Padding)
    cropped_lp = original_img[y1:y2, x1:x2]
    
    if cropped_lp.size == 0:
        print("Lỗi: Ảnh cắt ra bị rỗng!")
        return

    # [DEBUG ẢNH 2] Ảnh biển số cắt ra
    path_2 = f"{OUTPUT_DIR}/2_Cropped_No_Padding.jpg"
    cv2.imwrite(path_2, cropped_lp)
    print(f"   -> Đã lưu: {path_2}")

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 3: TIỀN XỬ LÝ (GRAYSCALE)
    # -------------------------------------------------------------------------
    gray = cv2.cvtColor(cropped_lp, cv2.COLOR_BGR2GRAY)
    
    # [DEBUG ẢNH 3] Ảnh xám đầu vào cho OCR
    path_3 = f"{OUTPUT_DIR}/3_Grayscale_Input.jpg"
    cv2.imwrite(path_3, gray)
    print(f"   -> Đã lưu: {path_3}")

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 4: CHẠY EASYOCR & VISUALIZE
    # -------------------------------------------------------------------------
    print("4. Chạy EasyOCR...")
    results = ocr_reader.readtext(gray, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-.')

    # Tạo ảnh màu từ ảnh xám để vẽ khung đỏ/xanh lên được
    vis_ocr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    raw_text_accumulated = ""
    valid_text_accumulated = ""
    
    print("\n   [CHI TIẾT KÝ TỰ]")
    for i, (bbox, text, prob) in enumerate(results):
        (tl, tr, br, bl) = bbox
        tl = (int(tl[0]), int(tl[1]))
        br = (int(br[0]), int(br[1]))
        
        raw_text_accumulated += text

        # Lọc tin cậy 0.3
        if prob > 0.3:
            color = (0, 255, 0) # XANH LÁ (OK)
            valid_text_accumulated += text
            status = "OK"
        else:
            color = (0, 0, 255) # ĐỎ (LOẠI)
            status = "LOẠI"

        # Vẽ khung và chữ
        cv2.rectangle(vis_ocr, tl, br, color, 1)
        # Vẽ nền đen nhỏ cho chữ dễ đọc
        cv2.putText(vis_ocr, f"{text}", (tl[0], tl[1] - 3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # [DEBUG PHỤ] Cắt riêng từng ký tự để soi
        char_crop = cropped_lp[tl[1]:br[1], tl[0]:br[0]]
        if char_crop.size > 0:
            cv2.imwrite(f"{OUTPUT_DIR}/Char_{i}_{text}_{status}.jpg", char_crop)
        
        print(f"   - '{text}' | Prob: {prob:.2f} | -> {status}")

    # [DEBUG ẢNH 4] Kết quả OCR trực quan
    path_4 = f"{OUTPUT_DIR}/4_OCR_Visualized.jpg"
    cv2.imwrite(path_4, vis_ocr)
    print(f"   -> Đã lưu: {path_4}")

    # -------------------------------------------------------------------------
    # GIAI ĐOẠN 5: HẬU XỬ LÝ (LOGIC XE MÁY)
    # -------------------------------------------------------------------------
    final_plate = smart_process_plate(valid_text_accumulated)

    print("\n================ KẾT QUẢ CUỐI CÙNG ================")
    print(f"1. AI đọc thô:      {raw_text_accumulated}")
    print(f"2. Sau khi lọc 30%: {valid_text_accumulated}")
    print(f"3. Logic Xe Máy:    {final_plate}")
    print("===================================================")

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("Đang tải Models (YOLO + EasyOCR)...")
    try:
        # Load 1 lần dùng mãi
        yolo = YOLO(MODEL_PATH)
        reader = easyocr.Reader(['en'], gpu=True) # gpu=False nếu không có Card rời

        run_full_debug(IMAGE_PATH, yolo, reader)
        
        print(f"\nKiểm tra thư mục '{OUTPUT_DIR}' để xem toàn bộ ảnh quy trình.")
    except Exception as e:
        print(f"Lỗi: {e}")