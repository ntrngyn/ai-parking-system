import os
import cv2
import numpy as np
import re
import easyocr
from ultralytics import YOLO

# =============================================================================
# CẤU HÌNH ĐƯỜNG DẪN (BẠN CHỈ CẦN SỬA Ở ĐÂY)
# =============================================================================
IMAGE_PATH = "experiment_data/0000_08244_b.jpg"        # Đường dẫn ảnh xe cần test
MODEL_PATH = "models/license_plate_detector.pt" # Đường dẫn model YOLO
OUTPUT_DIR = "debug_plate"                  # Thư mục chứa ảnh kết quả

# Tạo thư mục output nếu chưa có
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# =============================================================================
# CÁC HÀM HỖ TRỢ (GIỮ NGUYÊN TỪ CODE CỦA BẠN)
# =============================================================================

def smart_process_plate(raw_text):
    """
    Hàm hậu xử lý CHUYÊN DỤNG CHO XE MÁY
    Định dạng chuẩn: 59-X1 123.45 hoặc 29-H1 1234
    """
    # 1. Regex: Giữ lại cả dấu chấm (.) và gạch ngang (-)
    cleaned_text = re.sub(r'[^A-Z0-9\-\.]', '', raw_text).upper()
    chars = list(cleaned_text)
    
    # Map chuyển đổi
    dict_char_to_num = {'B': '8', 'I': '1', 'O': '0', 'Q': '0', 'S': '5', 'Z': '2', 'A': '4', 'G': '6'}
    dict_num_to_char = {'8': 'B', '5': 'S', '0': 'D', '1': 'I', '2': 'Z', '4': 'A', '6': 'G'}
    
    # -------------------------------------------------------------
    # BƯỚC 1: XỬ LÝ 2 SỐ ĐẦU (MÃ TỈNH) -> LUÔN LÀ SỐ
    # -------------------------------------------------------------
    if len(chars) >= 2:
        for i in [0, 1]:
            # Nếu gặp chữ (VD: S, B) thì ép về số (5, 8)
            if chars[i] in dict_char_to_num:
                chars[i] = dict_char_to_num[chars[i]]

    # -------------------------------------------------------------
    # BƯỚC 2: XỬ LÝ DẤU GẠCH NGANG (KÝ TỰ THỨ 3)
    # -------------------------------------------------------------
    # Xe máy bắt buộc phải có dấu gạch sau mã tỉnh (VD: 59-...)
    if len(chars) > 2:
        # Trường hợp 1: AI đọc nhầm thành dấu chấm (59.X1) -> Sửa thành gạch ngang
        if chars[2] == '.':
            chars[2] = '-'
            
        # Trường hợp 2: AI quên đọc dấu, các chữ dính liền (59X1...)
        # Nếu ký tự thứ 3 là Chữ hoặc Số -> Chứng tỏ thiếu dấu -> Chèn dấu vào
        elif chars[2] != '-':
            chars.insert(2, '-') 
            # Lúc này list đã dài thêm 1 ký tự, index các chữ sau sẽ bị đẩy lùi

    # -------------------------------------------------------------
    # BƯỚC 3: XỬ LÝ SERIES (SAU DẤU GẠCH)
    # Cấu trúc lúc này chắc chắn là: [SỐ][SỐ][-][CHỮ][SỐ]...
    # Index tương ứng:                0    1   2    3    4
    # -------------------------------------------------------------
    
    # Index 3: Series Chữ (VD: L trong 59-L1) -> Ép về CHỮ
    if len(chars) > 3:
        if chars[3] in dict_num_to_char:
            chars[3] = dict_num_to_char[chars[3]]

    # Index 4: Series Số (VD: 1 trong 59-L1) -> Ép về SỐ
    if len(chars) > 4:
        if chars[4] in dict_char_to_num:
            chars[4] = dict_char_to_num[chars[4]]

    # -------------------------------------------------------------
    # BƯỚC 4: CÁC KÝ TỰ CÒN LẠI (PHẦN SỐ XE) -> ÉP VỀ SỐ
    # -------------------------------------------------------------
    for i in range(5, len(chars)):
        # Nếu là dấu chấm (của biển 5 số: 123.45) thì BỎ QUA, giữ nguyên
        if chars[i] == '.': continue
        
        # Nếu là chữ thì ép về số
        if chars[i] in dict_char_to_num:
            chars[i] = dict_char_to_num[chars[i]]

    final_plate = "".join(chars)
    return final_plate

# =============================================================================
# HÀM XỬ LÝ CHÍNH & DEBUG (CORE LOGIC)
# =============================================================================

def run_debug_pipeline(image_path, lp_detector, ocr_reader):
    print(f"--- Đang xử lý ảnh: {image_path} ---")
    
    # 0. Đọc ảnh đầu vào
    image = cv2.imread(image_path)
    if image is None:
        print("Lỗi: Không tìm thấy ảnh hoặc không đọc được ảnh!")
        return

    # ---------------------------------------------------------
    # GIAI ĐOẠN 1: PHÁT HIỆN VỊ TRÍ (YOLO)
    # ---------------------------------------------------------
    lp_results = lp_detector(image, conf=0.35, verbose=False)
    
    if not lp_results[0].boxes:
        print("-> YOLO không tìm thấy biển số nào!")
        return None

    # Lấy box tốt nhất
    best_box = max(lp_results[0].boxes, key=lambda box: box.conf)
    x1_raw, y1_raw, x2_raw, y2_raw = map(int, best_box.xyxy[0])
    conf_score = float(best_box.conf)

    # [DEBUG 1] Vẽ khung chữ nhật lên ảnh gốc
    img_debug_1 = image.copy()
    cv2.rectangle(img_debug_1, (x1_raw, y1_raw), (x2_raw, y2_raw), (0, 255, 0), 3)
    cv2.putText(img_debug_1, f"Conf: {conf_score:.2f}", (x1_raw, y1_raw - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    path_step1 = f"{OUTPUT_DIR}/Step1_YOLO_Detection.jpg"
    cv2.imwrite(path_step1, img_debug_1)
    print(f"1. Đã lưu ảnh phát hiện YOLO: {path_step1}")

    # ---------------------------------------------------------
    # GIAI ĐOẠN 2: CẮT ẢNH (CROPPING & PADDING)
    # ---------------------------------------------------------
    h, w = image.shape[:2]
    # Logic padding như code của bạn
    x1 = max(0, x1_raw - 5)
    y1 = max(0, y1_raw - 5)
    x2 = min(w, x2_raw + 5)
    y2 = min(h, y2_raw + 5)
    
    cropped_lp = image[y1:y2, x1:x2]

    # [DEBUG 2] Lưu ảnh cắt
    path_step2 = f"{OUTPUT_DIR}/Step2_Cropped.jpg"
    cv2.imwrite(path_step2, cropped_lp)
    print(f"2. Đã lưu ảnh cắt (Crop): {path_step2}")

    # ---------------------------------------------------------
    # GIAI ĐOẠN 3: TIỀN XỬ LÝ (GRAYSCALE)
    # ---------------------------------------------------------
    gray = cv2.cvtColor(cropped_lp, cv2.COLOR_BGR2GRAY)
    processed = gray # Code của bạn chọn giữ nguyên Gray

    # [DEBUG 3] Lưu ảnh xám
    path_step3 = f"{OUTPUT_DIR}/Step3_Grayscale.jpg"
    cv2.imwrite(path_step3, processed)
    print(f"3. Đã lưu ảnh xám (Preprocess): {path_step3}")

    # ---------------------------------------------------------
    # GIAI ĐOẠN 4: NHẬN DIỆN CHỮ (OCR) & VISUALIZE KẾT QUẢ
    # ---------------------------------------------------------
    results = ocr_reader.readtext(processed, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-.')

    # [DEBUG 4] Vẽ chi tiết những gì OCR nhìn thấy
    # Chuyển ảnh xám về lại ảnh màu giả lập để vẽ bút màu lên được (vẽ màu đỏ/xanh)
    img_debug_4 = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
    
    full_text = ""
    print("\n--- CHI TIẾT OCR ĐỌC ĐƯỢC ---")
    
    for (bbox, text, prob) in results:
        (tl, tr, br, bl) = bbox
        tl = (int(tl[0]), int(tl[1]))
        br = (int(br[0]), int(br[1]))

        # Logic lọc: > 0.3 là Xanh (Lấy), <= 0.3 là Đỏ (Bỏ)
        if prob > 0.3:
            color = (0, 255, 0) # Xanh lá
            status = "LẤY"
            full_text += text
        else:
            color = (0, 0, 255) # Đỏ
            status = "LOẠI"
        
        # Vẽ khung bao quanh chữ
        cv2.rectangle(img_debug_4, tl, br, color, 1)
        # Viết chữ và độ tin cậy lên ảnh
        cv2.putText(img_debug_4, f"{text} ({prob:.2f})", (tl[0], tl[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        print(f"  > Text: '{text}' | Độ tin cậy: {prob:.2f} | -> {status}")

    path_step4 = f"{OUTPUT_DIR}/Step4_OCR_Result.jpg"
    cv2.imwrite(path_step4, img_debug_4)
    print(f"4. Đã lưu ảnh kết quả OCR: {path_step4}")

    # ---------------------------------------------------------
    # GIAI ĐOẠN 5: HẬU XỬ LÝ (POST-PROCESSING)
    # ---------------------------------------------------------
    final_plate = smart_process_plate(full_text)
    
    print(f"\n=== KẾT QUẢ CUỐI CÙNG: {final_plate} ===")
    return final_plate

# =============================================================================
# MAIN RUN
# =============================================================================
if __name__ == "__main__":
    # 1. Khởi tạo Model (Chỉ load 1 lần)
    print("Đang tải model YOLO và EasyOCR...")
    
    try:
        yolo_model = YOLO(MODEL_PATH)
        reader = easyocr.Reader(['en'], gpu=True) # Để gpu=False nếu máy không có card rời
        
        # 2. Chạy thử nghiệm
        run_debug_pipeline(IMAGE_PATH, yolo_model, reader)
        
        print(f"\nĐã hoàn tất! Hãy kiểm tra thư mục '{OUTPUT_DIR}' để xem 4 ảnh quy trình.")
        
    except Exception as e:
        print(f"Gặp lỗi: {e}")
        print("Gợi ý: Kiểm tra lại đường dẫn ảnh và đường dẫn model YOLO.")