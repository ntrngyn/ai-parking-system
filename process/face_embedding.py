import os
import cv2
import numpy as np
from deepface import DeepFace

# =============================================================================
# CẤU HÌNH ĐƯỜNG DẪN
# =============================================================================
IMAGE_PATH = "experiment_data/p3_in.jpg" # Thay ảnh khuôn mặt bạn muốn test vào đây
OUTPUT_DIR = "debug_face"             # Thư mục chứa ảnh kết quả

# Tạo thư mục output
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# =============================================================================
# HÀM HỖ TRỢ VISUALIZE VECTOR
# =============================================================================
def draw_embedding_visual(embedding, output_path):
    """
    Vẽ một biểu đồ dạng 'mã vạch' để hình dung vector 512 chiều.
    Vector AI là những con số trừu tượng, ta sẽ biến nó thành màu sắc.
    """
    # Chuẩn hóa vector về đoạn 0-255 để vẽ màu
    emb_array = np.array(embedding)
    norm_emb = ((emb_array - emb_array.min()) / (emb_array.max() - emb_array.min()) * 255).astype(np.uint8)
    
    # Reshape thành lưới chữ nhật để dễ nhìn (VD: 16x32 = 512)
    # Nếu model Facenet512 (512 chiều)
    h_grid, w_grid = 16, 32
    if len(norm_emb) != 512:
        # Fallback nếu dùng model khác
        h_grid = 1
        w_grid = len(norm_emb)
        
    grid = norm_emb.reshape((h_grid, w_grid))
    
    # Phóng to ảnh lên để nhìn rõ (mỗi điểm đặc trưng thành 1 ô vuông 20x20px)
    scale = 20
    visual_img = cv2.resize(grid, (w_grid * scale, h_grid * scale), interpolation=cv2.INTER_NEAREST)
    
    # Tô màu (Heatmap)
    heatmap = cv2.applyColorMap(visual_img, cv2.COLORMAP_JET)
    
    cv2.imwrite(output_path, heatmap)
    print(f"   -> Đã tạo biểu đồ vector: {output_path}")

# =============================================================================
# LOGIC CHÍNH
# =============================================================================
def run_face_debug(img_path):
    print(f"--- Đang xử lý khuôn mặt: {img_path} ---")
    
    # 0. Đọc ảnh gốc
    img = cv2.imread(img_path)
    if img is None:
        print("Lỗi: Không đọc được ảnh đầu vào!")
        return

    # Lưu ảnh gốc vào folder debug để dễ so sánh
    cv2.imwrite(f"{OUTPUT_DIR}/Step0_Original.jpg", img)

    # ---------------------------------------------------------
    # GIAI ĐOẠN 1 & 2: PHÁT HIỆN VÀ TRÍCH XUẤT ĐẶC TRƯNG
    # ---------------------------------------------------------
    print("1. Đang chạy DeepFace (RetinaFace + Facenet512)... (Vui lòng chờ)")
    
    try:
        # Hàm represent làm tất cả: Detect -> Align -> Embed
        # result là một list các khuôn mặt tìm thấy
        results = DeepFace.represent(
            img_path=img_path,
            model_name='Facenet512',
            enforce_detection=True,
            detector_backend='retinaface'
        )
        
        # Giả sử chỉ lấy khuôn mặt đầu tiên (lớn nhất/rõ nhất)
        face_data = results[0]
        embedding = face_data['embedding']
        facial_area = face_data['facial_area']
        
        # Lấy tọa độ
        x = facial_area['x']
        y = facial_area['y']
        w = facial_area['w']
        h = facial_area['h']
        
        # [DEBUG 1] Vẽ khung Detection lên ảnh gốc
        img_detect = img.copy()
        cv2.rectangle(img_detect, (x, y), (x+w, y+h), (0, 255, 0), 3)
        cv2.putText(img_detect, "RetinaFace Detect", (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        path_step1 = f"{OUTPUT_DIR}/Step1_Detection.jpg"
        cv2.imwrite(path_step1, img_detect)
        print(f"2. Đã lưu ảnh phát hiện khuôn mặt: {path_step1}")

        # [DEBUG 2] Cắt khuôn mặt (Alignment)
        # Đây là phần ảnh thực tế mà AI sẽ "nhìn" để nhận diện
        # (Lưu ý: DeepFace có thể align/xoay ảnh ngầm, đây là ảnh cắt theo box)
        face_crop = img[y:y+h, x:x+w]
        path_step2 = f"{OUTPUT_DIR}/Step2_Cropped_Face.jpg"
        if face_crop.size > 0:
            cv2.imwrite(path_step2, face_crop)
            print(f"3. Đã lưu ảnh cắt khuôn mặt: {path_step2}")

        # [DEBUG 3] Trực quan hóa Embedding (Vector 512 chiều)
        # Vector này chính là "chữ ký" của khuôn mặt dùng để so sánh
        print(f"4. Đã tạo ra vector đặc trưng (Embedding): {len(embedding)} chiều.")
        print(f"   -> Data (5 số đầu): {embedding[:5]} ...")
        # print(embedding)
        
        path_step3 = f"{OUTPUT_DIR}/Step3_Embedding_Visual.jpg"
        draw_embedding_visual(embedding, path_step3)
        
        print("\n=== HOÀN TẤT QUY TRÌNH XỬ LÝ KHUÔN MẶT ===")
        
    except ValueError:
        print("LỖI: Không tìm thấy khuôn mặt nào trong ảnh!")
        print("Gợi ý: Ảnh quá tối, mặt bị che, hoặc quay đi chỗ khác.")
    except Exception as e:
        print(f"Lỗi hệ thống: {str(e)}")

# =============================================================================
# MAIN RUN
# =============================================================================
if __name__ == "__main__":
    # Chạy quy trình
    run_face_debug(IMAGE_PATH)