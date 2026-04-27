import sys
import os
import cv2
import numpy as np
import re
import easyocr
import sqlite3
from datetime import datetime

# PyQt5 Imports
from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QTextEdit, QSizePolicy, QFileDialog, QMessageBox, QDialog
from PyQt5.QtGui import QFont, QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtMultimedia import QSound

# AI Libraries
from ultralytics import YOLO
from deepface import DeepFace
from scipy.spatial.distance import cosine

# =================================================================================
# PHẦN 1: CÁC HÀM TIỆN ÍCH & XỬ LÝ AI
# =================================================================================

# --- 1.1 Hàm xử lý ảnh giao diện (Global) ---
def convert_cv_qt(cv_img, width, height):
    """Chuyển đổi ảnh OpenCV sang QPixmap để hiển thị lên giao diện"""
    if cv_img is None: return QPixmap()
    rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
    p = convert_to_Qt_format.scaled(width, height, Qt.KeepAspectRatio)
    return QPixmap.fromImage(p)

# --- 1.2 Các hàm xử lý Biển số (Đã chuyển sang EasyOCR) ---
def smart_process_plate(raw_text):
    """
    Hàm hậu xử lý CHUYÊN DỤNG CHO XE MÁY
    Định dạng chuẩn: 59-X1 123.45 hoặc 29-H1 1234
    """
    # 1. Regex: Giữ lại cả dấu chấm (.) và gạch ngang (-)
    cleaned_text = re.sub(r'[^A-Z0-9\-\.]', '', raw_text).upper()
    chars = list(cleaned_text)
    
    # Map chuyển đổi lỗi thường gặp
    dict_char_to_num = {'B': '8', 'I': '1', 'O': '0', 'Q': '0', 'S': '5', 'Z': '2', 'A': '4', 'G': '6'}
    dict_num_to_char = {'8': 'B', '5': 'S', '0': 'D', '1': 'I', '2': 'Z', '4': 'A', '6': 'G'}
    
    # --- BƯỚC 1: 2 KÝ TỰ ĐẦU (MÃ TỈNH) -> LUÔN LÀ SỐ ---
    if len(chars) >= 2:
        for i in [0, 1]:
            if chars[i] in dict_char_to_num:
                chars[i] = dict_char_to_num[chars[i]]

    # --- BƯỚC 2: KÝ TỰ THỨ 3 (DẤU PHÂN CÁCH) ---
    if len(chars) > 2:
        # Nếu AI đọc nhầm thành dấu chấm (.) -> Sửa thành gạch ngang (-)
        if chars[2] == '.':
            chars[2] = '-'
            
        # Nếu thiếu dấu (các chữ dính liền), chèn thêm gạch ngang
        elif chars[2] != '-':
            chars.insert(2, '-') 

    # --- BƯỚC 3: SERIES (SAU DẤU GẠCH) ---
    # Lúc này cấu trúc là: [SỐ][SỐ][-][CHỮ][SỐ]...
    
    # Index 3: Series Chữ (VD: L trong 59-L1) -> Ép về CHỮ
    if len(chars) > 3:
        if chars[3] in dict_num_to_char:
            chars[3] = dict_num_to_char[chars[3]]

    # Index 4: Series Số (VD: 1 trong 59-L1) -> Ép về SỐ
    if len(chars) > 4:
        if chars[4] in dict_char_to_num:
            chars[4] = dict_char_to_num[chars[4]]

    # --- BƯỚC 4: PHẦN SỐ CUỐI -> ÉP VỀ SỐ ---
    for i in range(5, len(chars)):
        # Bỏ qua dấu chấm (của biển 5 số: 123.45)
        if chars[i] == '.': continue
        
        # Nếu là chữ thì ép về số
        if chars[i] in dict_char_to_num:
            chars[i] = dict_char_to_num[chars[i]]

    final_plate = "".join(chars)
    return final_plate

def recognize_plate(image, lp_detector, ocr_reader):
    # 1. Phát hiện biển số bằng YOLO (ngưỡng 0.35 để bắt nhạy hơn)
    lp_results = lp_detector(image, conf=0.35, verbose=False)
    if not lp_results[0].boxes: 
        return None
    
    # Lấy box có độ tin cậy cao nhất
    best_box = max(lp_results[0].boxes, key=lambda box: box.conf)
    x1, y1, x2, y2 = map(int, best_box.xyxy[0])
    
    # Cắt ảnh đúng theo khung YOLO (Đã bỏ padding +/- 5px theo yêu cầu)
    cropped_lp = image[y1:y2, x1:x2]

    # Kiểm tra ảnh cắt có hợp lệ không
    if cropped_lp.size == 0:
        return None

    # 2. Tiền xử lý ảnh cho EasyOCR
    # EasyOCR đời mới hoạt động tốt trên ảnh xám
    processed = cv2.cvtColor(cropped_lp, cv2.COLOR_BGR2GRAY)

    # 3. Đọc chữ bằng EasyOCR
    # allowlist: Thêm dấu '-' và '.' vào danh sách cho phép
    results = ocr_reader.readtext(processed, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-.')

    # 4. Lọc và ghép kết quả
    full_text = ""
    for (bbox, text, prob) in results:
        if prob > 0.3:
            full_text += text

    # 5. Hậu xử lý logic xe máy
    if not full_text: return None
    
    clean_text = smart_process_plate(full_text)
    return clean_text

# --- 1.3 Các hàm xử lý Khuôn mặt ---
def get_face_embedding(image):
    try:
        embedding_obj = DeepFace.represent(
            img_path=image, 
            model_name='Facenet512', 
            enforce_detection=True, 
            detector_backend='retinaface' # Hoặc 'opencv' cho nhanh, 'retinaface' cho chính xác
        )
        return embedding_obj[0]['embedding'], None 
    except ValueError:
        return None, "Không tìm thấy khuôn mặt! Vui lòng nhìn thẳng vào camera."
    except Exception as e:
        return None, f"Lỗi hệ thống nhận diện: {str(e)}"

def verify_faces(embedding1, embedding2, threshold=0.2407):
    try:
        score = cosine(embedding1, embedding2)
        return score <= threshold, score
    except:
        return False, 1.0

# =================================================================================
# PHẦN 2: QUẢN LÝ CSDL & FILE
# =================================================================================
class ParkingDatabase:
    def __init__(self, db_file="parking.db"):
        self.db_file = db_file
        self.conn = None
        self.cursor = None
        self.connect()
        self.init_table()

    def connect(self):
        try:
            self.conn = sqlite3.connect(self.db_file, check_same_thread=False)
            self.cursor = self.conn.cursor()
            print("Đã kết nối Database thành công.")
        except Exception as e:
            print(f"Lỗi kết nối Database: {e}")

    def init_table(self):
        if self.conn:
            self.cursor.execute("""
                CREATE TABLE IF NOT EXISTS parking_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT,
                    checkin_time TEXT,
                    checkout_time TEXT,
                    face_embedding BLOB,
                    face_image_path TEXT,
                    plate_image_path TEXT,
                    status TEXT
                )
            """)
            self.conn.commit()

    def close(self):
        if self.conn:
            self.conn.close()

    def add_checkin(self, plate_number, face_embedding, face_img, plate_img):
        now = datetime.now()
        date_str = now.strftime("%Y_%m_%d")
        time_str = now.strftime("%H%M%S")
        
        save_dir = f"images/checkin/{date_str}"
        if not os.path.exists(save_dir): os.makedirs(save_dir, exist_ok=True)
        
        path_face = f"{save_dir}/{plate_number}_{time_str}_face.jpg"
        path_plate = f"{save_dir}/{plate_number}_{time_str}_plate.jpg"
        
        cv2.imwrite(path_face, face_img)
        cv2.imwrite(path_plate, plate_img)
        
        embedding_bytes = np.array(face_embedding).astype(np.float32).tobytes()
        
        self.cursor.execute("""
            INSERT INTO parking_records 
            (plate_number, checkin_time, face_embedding, face_image_path, plate_image_path, status) 
            VALUES (?, ?, ?, ?, ?, 'IN')""",
            (plate_number, now.isoformat(), embedding_bytes, path_face, path_plate)
        )
        self.conn.commit()

    def get_checkin_info(self, plate_number):
        self.cursor.execute("""
            SELECT id, checkin_time, face_embedding, face_image_path 
            FROM parking_records 
            WHERE plate_number = ? AND status = 'IN'
        """, (plate_number,))
        
        record = self.cursor.fetchone()
        if not record: return None, None, None
            
        record_id, _, embedding_blob, face_path = record
        saved_embedding = np.frombuffer(embedding_blob, dtype=np.float32)
        
        saved_face_img = None
        if face_path and os.path.exists(face_path):
            saved_face_img = cv2.imread(face_path)
            
        return record_id, saved_embedding, saved_face_img

    def update_checkout(self, record_id):
        self.cursor.execute("UPDATE parking_records SET checkout_time = ?, status = 'OUT' WHERE id = ?", 
                       (datetime.now().isoformat(), record_id))
        self.conn.commit()

    def check_plate_status(self, plate_number):
        self.cursor.execute("SELECT status, checkout_time FROM parking_records WHERE plate_number = ? ORDER BY id DESC LIMIT 1", (plate_number,))
        data = self.cursor.fetchone()
        
        if data is None: return 0, None      # Chưa từng gửi
        status, checkout_time = data
        if status == 'IN': return 1, None    # Đang gửi
        return 2, checkout_time              # Đã ra

    def save_checkout_evidence(self, plate_number, face_img, plate_img):
        try:
            now = datetime.now()
            date_str = now.strftime("%Y_%m_%d")
            time_str = now.strftime("%H%M%S")
            
            save_dir = f"images/checkout/{date_str}"
            if not os.path.exists(save_dir): os.makedirs(save_dir, exist_ok=True)
            
            path_face = f"{save_dir}/{plate_number}_{time_str}_face_OUT.jpg"
            path_plate = f"{save_dir}/{plate_number}_{time_str}_plate_OUT.jpg"
            
            cv2.imwrite(path_face, face_img)
            cv2.imwrite(path_plate, plate_img)
        except Exception as e:
            print(f"Lỗi lưu ảnh evidence: {e}")

# =================================================================================
# PHẦN 3: WORKER & DIALOG
# =================================================================================

class AIWorker(QThread):
    success_signal = pyqtSignal(str, object, str, object, object) 
    error_signal = pyqtSignal(str)

    def __init__(self, app_instance, task_type, face_img, plate_img):
        super().__init__()
        self.app = app_instance
        self.task_type = task_type
        self.face_img = face_img
        self.plate_img = plate_img

    def run(self):
        try:
            # 1. Xử lý biển số bằng EasyOCR
            # Truyền lp_detector và ocr_reader từ App vào
            plate = recognize_plate(self.plate_img, self.app.lp_detector, self.app.ocr_reader)
            
            if plate is None:
                plate = "" 

            # 2. Xử lý khuôn mặt
            embedding, error_msg = get_face_embedding(self.face_img)
            
            if embedding is None:
                self.error_signal.emit(error_msg) 
                return

            self.success_signal.emit(plate, embedding, self.task_type, self.face_img, self.plate_img)
            
        except Exception as e:
            self.error_signal.emit(f"Lỗi xử lý: {str(e)}")

class SecurityDialog(QDialog):
    def __init__(self, parent, current_img, saved_img, plate, percent):
        super().__init__(parent)
        self.setWindowTitle("CẢNH BÁO AN NINH")
        if parent: self.setGeometry(parent.geometry())
        else: self.setFixedSize(1280, 720)

        self.setStyleSheet("background-color: #2b2b2b; color: #ffffff;")
        layout = QVBoxLayout()
        layout.setContentsMargins(30, 20, 30, 30) 
        layout.setSpacing(20)

        lbl_title = QLabel(f"CẢNH BÁO: XE {plate}")
        lbl_title.setStyleSheet("font-size: 32px; font-weight: bold; color: #e74c3c; margin-bottom: 10px;")
        lbl_title.setAlignment(Qt.AlignCenter)
        layout.addWidget(lbl_title)

        img_layout = QHBoxLayout()
        img_layout.setSpacing(40)
        
        # Cột trái
        left_layout = QVBoxLayout()
        lbl_txt_saved = QLabel("ẢNH CHECK-IN")
        lbl_txt_saved.setAlignment(Qt.AlignCenter)
        lbl_txt_saved.setStyleSheet("font-weight: bold; font-size: 20px; color: #f1c40f;")
        left_layout.addWidget(lbl_txt_saved)
        self.lbl_saved = QLabel()
        self.lbl_saved.setFixedSize(580, 480)
        self.lbl_saved.setStyleSheet("border: 4px solid #7f8c8d; background-color: #000;")
        self.lbl_saved.setAlignment(Qt.AlignCenter)
        if saved_img is not None: self.lbl_saved.setPixmap(convert_cv_qt(saved_img, 580, 480))
        left_layout.addWidget(self.lbl_saved)
        img_layout.addLayout(left_layout)

        # Cột phải
        right_layout = QVBoxLayout()
        lbl_txt_current = QLabel("ẢNH CHECK-OUT")
        lbl_txt_current.setAlignment(Qt.AlignCenter)
        lbl_txt_current.setStyleSheet("font-weight: bold; font-size: 20px; color: #f1c40f;")
        right_layout.addWidget(lbl_txt_current)
        self.lbl_current = QLabel()
        self.lbl_current.setFixedSize(580, 480)
        self.lbl_current.setStyleSheet("border: 4px solid #7f8c8d; background-color: #000;") 
        self.lbl_current.setAlignment(Qt.AlignCenter)
        if current_img is not None: self.lbl_current.setPixmap(convert_cv_qt(current_img, 580, 480))
        right_layout.addWidget(self.lbl_current)
        img_layout.addLayout(right_layout)

        layout.addLayout(img_layout)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(30)
        self.btn_deny = QPushButton("TỪ CHỐI")
        self.btn_deny.setMinimumHeight(70)
        self.btn_deny.clicked.connect(self.reject)
        self.btn_deny.setStyleSheet("QPushButton { background-color: #c0392b; color: white; font-weight: bold; font-size: 18px; border-radius: 8px; }")
        
        self.btn_allow = QPushButton("XÁC NHẬN")
        self.btn_allow.setMinimumHeight(70)
        self.btn_allow.clicked.connect(self.accept)
        self.btn_allow.setStyleSheet("QPushButton { background-color: #27ae60; color: white; font-weight: bold; font-size: 18px; border-radius: 8px; }")
        
        btn_layout.addWidget(self.btn_deny)
        btn_layout.addWidget(self.btn_allow)
        layout.addLayout(btn_layout)
        self.setLayout(layout)

class ConfirmDialog(QDialog):
    def __init__(self, parent, cv_img, ai_text):
        super().__init__(parent)
        if parent: self.setGeometry(parent.geometry())
        else: self.setFixedSize(1280, 720)
        
        is_error_mode = not ai_text 
        self.setWindowTitle("XÁC NHẬN BIỂN SỐ")
        self.setStyleSheet("background-color: #2b2b2b; color: #ffffff; font-family: Arial;")
        self.final_text = ai_text if ai_text else ""
        
        layout = QVBoxLayout()
        layout.setContentsMargins(40, 20, 40, 40) 
        
        lbl_title = QLabel("KIỂM TRA LẠI KẾT QUẢ TỪ AI:" if not is_error_mode else "AI KHÔNG ĐỌC ĐƯỢC - VUI LÒNG NHẬP:")
        lbl_title.setStyleSheet(f"font-weight: bold; font-size: 26px; color: {'#f1c40f' if not is_error_mode else '#e74c3c'};")
        lbl_title.setAlignment(Qt.AlignCenter)
        layout.addWidget(lbl_title)
        
        self.lbl_img = QLabel()
        self.lbl_img.setFixedSize(1150, 380)
        self.lbl_img.setStyleSheet("border: 3px solid #7f8c8d; background-color: #000;")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        if cv_img is not None: self.lbl_img.setPixmap(convert_cv_qt(cv_img, 1150, 380))
        layout.addWidget(self.lbl_img, alignment=Qt.AlignCenter)
        
        lbl_input = QLabel("Biển số xe:")
        lbl_input.setStyleSheet("font-weight: bold; font-size: 20px;")
        layout.addWidget(lbl_input)
        
        self.txt_plate = QTextEdit()
        self.txt_plate.setText(ai_text if ai_text else "")
        self.txt_plate.setFixedHeight(80)
        self.txt_plate.setStyleSheet("QTextEdit { background-color: white; color: #2c3e50; font-size: 45px; font-weight: bold; border-radius: 10px; }")
        self.txt_plate.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.txt_plate)
        
        if is_error_mode: self.txt_plate.setFocus()
        else: self.txt_plate.selectAll()
        
        btn_layout = QHBoxLayout()
        btn_cancel = QPushButton("HỦY BỎ (ESC)")
        btn_cancel.setMinimumHeight(70)
        btn_cancel.setStyleSheet("QPushButton { background-color: #c0392b; color: white; font-weight: bold; font-size: 18px; border-radius: 10px; }")
        btn_cancel.clicked.connect(self.reject)
        
        btn_ok = QPushButton("XÁC NHẬN (ENTER)")
        btn_ok.setMinimumHeight(70)
        btn_ok.setDefault(True)
        btn_ok.setStyleSheet("QPushButton { background-color: #27ae60; color: white; font-weight: bold; font-size: 18px; border-radius: 10px; }")
        btn_ok.clicked.connect(self.accept_data)
        
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_ok)
        layout.addLayout(btn_layout)
        self.setLayout(layout)
        
    def accept_data(self):
        raw = self.txt_plate.toPlainText().strip().upper()
        cleaned = re.sub(r'[^A-Z0-9]', '', raw)
        self.final_text = cleaned
        self.accept()

    def get_plate_text(self):
        return self.final_text

# =================================================================================
# PHẦN 4: MAIN APP
# =================================================================================

class ParkingApp(QWidget):
    def __init__(self):
        super().__init__()
        self.is_manual_mode = False
        self.db = ParkingDatabase()
        self.initUI()
        self.log_message("Đã kết nối Database thành công.", "#2ecc71")
        self.log_message(f"--------------------------------------------------")
        self.initModels()
        self.initCamera()

    def initModels(self):
        self.log_message("Hệ thống đang khởi động AI...")
        self.log_message(f"--------------------------------------------------")
        QApplication.processEvents()
        
        model_dir = "models/" 
        
        try:
            # 1. Load YOLO: Chỉ cần model detect biển số
            self.lp_detector = YOLO(os.path.join(model_dir, 'license_plate_detector.pt'))
            self.log_message("Đã tải YOLO Detect Biển số.")
            self.log_message(f"--------------------------------------------------")

            # 2. Khởi tạo EasyOCR
            self.log_message("⏳ Đang khởi tạo EasyOCR...")
            self.log_message(f"--------------------------------------------------")
            # gpu=True nếu máy có card rời NVIDIA, False nếu dùng CPU
            self.ocr_reader = easyocr.Reader(['en'], gpu=True) 
            self.log_message("Đã tải xong EasyOCR.")
            self.log_message(f"--------------------------------------------------")

            # 3. Pre-load DeepFace
            self.log_message("⏳ Đang load model Facenet512...")
            self.log_message(f"--------------------------------------------------")
            _ = DeepFace.build_model("Facenet512")
            dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
            _ = get_face_embedding(dummy_img) 
            
            self.log_message("HOÀN TẤT KHỞI ĐỘNG HỆ THỐNG.")
            self.log_message(f"--------------------------------------------------")
        except Exception as e:
            self.log_message(f"Lỗi tải model: {str(e)}", "red")
            self.log_message(f"--------------------------------------------------")

    def initUI(self):
        self.setWindowTitle('Hệ thống Quản lý Bãi xe Thông minh - AI Parking (EasyOCR)')
        self.setFixedSize(1280, 720)
        self.setWindowFlags(Qt.Window | Qt.WindowMinimizeButtonHint | Qt.WindowCloseButtonHint)
        self.setStyleSheet("""
            QWidget { background-color: #2b2b2b; color: #ffffff; font-family: 'Segoe UI', Arial, sans-serif; font-size: 14px; }
            QLabel { font-weight: bold; }
            QGroupBox { border: 2px solid #555; border-radius: 10px; margin-top: 10px; font-weight: bold; color: #ddd; }
            QPushButton { border-radius: 10px; padding: 10px; font-weight: bold; font-size: 16px; }
            QPushButton:hover { background-color: #444; }
            QTextEdit { background-color: #1e1e1e; border: 1px solid #444; border-radius: 5px; color: #00ff00; font-family: 'Consolas', monospace; }
        """)

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        header = QLabel("HỆ THỐNG GIỮ XE THÔNG MINH (AI PARKING)")
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("font-size: 24px; color: #4facfe; margin-bottom: 10px; font-weight: bold;")
        main_layout.addWidget(header)

        cam_layout = QHBoxLayout()
        self.cam_face = QLabel("CAMERA KHUÔN MẶT", self)
        self.cam_face.setAlignment(Qt.AlignCenter)
        self.cam_face.setStyleSheet("background-color: #000; border: 2px solid #7f8c8d; border-radius: 10px;")
        self.cam_face.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.cam_face.setMinimumHeight(400)
        self.cam_plate = QLabel("CAMERA BIỂN SỐ", self)
        self.cam_plate.setAlignment(Qt.AlignCenter)
        self.cam_plate.setStyleSheet("background-color: #000; border: 2px solid #7f8c8d; border-radius: 10px;")
        self.cam_plate.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.cam_plate.setMinimumHeight(400)
        cam_layout.addWidget(self.cam_plate)
        cam_layout.addWidget(self.cam_face)
        main_layout.addLayout(cam_layout, stretch=2)

        controls_layout = QHBoxLayout()
        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(15)

        self.btn_in = QPushButton("CHECK-IN (VÀO)", self)
        self.btn_in.setStyleSheet("QPushButton { background-color: #27ae60; color: white; } QPushButton:hover { background-color: #2ecc71; }")
        self.btn_in.setMinimumHeight(60)
        self.btn_in.clicked.connect(self.process_checkin)

        self.btn_out = QPushButton("CHECK-OUT (RA)", self)
        self.btn_out.setStyleSheet("QPushButton { background-color: #c0392b; color: white; } QPushButton:hover { background-color: #e74c3c; }")
        self.btn_out.setMinimumHeight(60)
        self.btn_out.clicked.connect(self.process_checkout)

        sub_btns = QHBoxLayout()
        self.btn_manual = QPushButton("Nhập Ảnh", self)
        self.btn_manual.setStyleSheet("background-color: #2980b9; color: white;")
        self.btn_manual.clicked.connect(self.load_manual_images)

        self.btn_swap = QPushButton("Đổi Cam", self)
        self.btn_swap.setStyleSheet("background-color: #d35400; color: white;")
        self.btn_swap.clicked.connect(self.swap_cameras)

        sub_btns.addWidget(self.btn_manual)
        sub_btns.addWidget(self.btn_swap)
        btn_layout.addWidget(self.btn_in)
        btn_layout.addWidget(self.btn_out)
        btn_layout.addLayout(sub_btns)

        self.log_box = QTextEdit(self)
        self.log_box.setReadOnly(True)
        self.log_box.setPlaceholderText("Trạng thái hệ thống sẽ hiển thị tại đây...")

        controls_layout.addLayout(btn_layout, stretch=1)
        controls_layout.addWidget(self.log_box, stretch=2)
        main_layout.addLayout(controls_layout, stretch=1)
        self.setLayout(main_layout)
        self.show()

    def initCamera(self):
        self.face_cam_id = 0
        self.plate_cam_id = 0
        self.single_mode = True
        
        tmp = cv2.VideoCapture(1)
        if tmp.isOpened():
            self.face_cam_id = 1
            self.plate_cam_id = 0
            self.single_mode = False
            tmp.release()
            self.log_message("Phát hiện 2 Camera.", "green")
            self.log_message(f"--------------------------------------------------")
        else:
            self.log_message("Chỉ có 1 Camera (Chế độ Single).", "orange")
            self.log_message(f"--------------------------------------------------")

        self.cap_face = cv2.VideoCapture(self.face_cam_id)
        if not self.single_mode:
            self.cap_plate = cv2.VideoCapture(self.plate_cam_id)
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def update_frame(self):
        frame_face, frame_plate = None, None
        
        if self.cap_face.isOpened():
            ret, frame = self.cap_face.read()
            if ret: frame_face = frame
            
        if self.single_mode:
            frame_plate = frame_face.copy() if frame_face is not None else None
        else:
            if hasattr(self, 'cap_plate') and self.cap_plate.isOpened():
                ret, frame = self.cap_plate.read()
                if ret: frame_plate = frame

        if frame_face is not None:
            self.current_frame_face = frame_face
            self.display_image(frame_face, self.cam_face)
            
        if frame_plate is not None:
            self.current_frame_plate = frame_plate
            self.display_image(frame_plate, self.cam_plate)

    def display_image(self, cv_img, label):
        pixmap = convert_cv_qt(cv_img, label.width(), label.height())
        label.setPixmap(pixmap)

    def set_buttons_state(self, enabled):
        self.btn_in.setEnabled(enabled)
        self.btn_out.setEnabled(enabled)
        self.btn_manual.setEnabled(enabled)
        if enabled:
            self.btn_in.setText("CHECK-IN (VÀO)")
            self.btn_out.setText("CHECK-OUT (RA)")
        else:
            self.btn_in.setText("Đang xử lý...")
            self.btn_out.setText("Vui lòng chờ...")

    def process_checkin(self):
        if not hasattr(self, 'current_frame_face'):
            self.log_message("Chưa có ảnh camera!", "red")
            self.log_message(f"--------------------------------------------------")
            return
        self.set_buttons_state(False)
        self.worker = AIWorker(self, 'CHECK_IN', self.current_frame_face.copy(), self.current_frame_plate.copy())
        self.worker.success_signal.connect(self.handle_ai_success)
        self.worker.error_signal.connect(self.handle_ai_error)
        self.worker.start()

    def process_checkout(self):
        if not hasattr(self, 'current_frame_face'):
            self.log_message("Chưa có ảnh camera!", "red")
            self.log_message(f"--------------------------------------------------")
            return
        self.set_buttons_state(False)
        self.worker = AIWorker(self, 'CHECK_OUT', self.current_frame_face.copy(), self.current_frame_plate.copy())
        self.worker.success_signal.connect(self.handle_ai_success)
        self.worker.error_signal.connect(self.handle_ai_error)
        self.worker.start()

    def handle_ai_success(self, ai_plate, embedding, task_type, face_img, plate_img):
        self.set_buttons_state(True)
        
        dlg = ConfirmDialog(self, plate_img, ai_plate)
        result = dlg.exec_() 
        if result != QDialog.Accepted:
            self.log_message("Đã hủy thao tác.", "orange")
            self.log_message(f"--------------------------------------------------")
            return 
            
        plate = dlg.get_plate_text()
        if not plate: 
             self.log_message("Biển số trống! Vui lòng thử lại.", "red")
             self.log_message(f"--------------------------------------------------")
             return

        curr_time = datetime.now().strftime("%H:%M:%S")

        if task_type == 'CHECK_IN':
            status_code, _ = self.db.check_plate_status(plate)
            if status_code == 1:
                self.log_message(f"CẢNH BÁO: Xe {plate} ĐANG Ở TRONG BÃI!", "red")
                self.log_message(f"--------------------------------------------------")
                self.play_sound("error")
            else:
                try:
                    self.db.add_checkin(plate, embedding, face_img, plate_img)
                    self.log_message(f"XE VÀO HỢP LỆ: {plate}", "#2ecc71")
                    self.log_message(f"Thời gian: {curr_time}", "white")
                    self.log_message(f"--------------------------------------------------")
                    self.play_sound("success")
                except Exception as e:
                    self.log_message(f"Lỗi ghi dữ liệu: {str(e)}", "red")
                    self.log_message(f"--------------------------------------------------")

        elif task_type == 'CHECK_OUT':
            record_id, saved_embedding, saved_face_img = self.db.get_checkin_info(plate)
            
            if not record_id:
                status_code, out_time = self.db.check_plate_status(plate)
                if status_code == 2:
                    t_out = datetime.fromisoformat(out_time).strftime("%H:%M:%S %d/%m")
                    self.log_message(f"XE ĐÃ RA LÚC: {t_out}", "orange")
                    self.log_message(f"--------------------------------------------------")
                else: 
                    self.log_message(f"XE LẠ: {plate} CHƯA TỪNG CHECK-IN!", "red")
                    self.log_message(f"--------------------------------------------------")
                self.play_sound("error")
                return

            is_valid, distance = verify_faces(saved_embedding, embedding)
            match_percent = int((1 - distance) * 100)
            if match_percent < 0: match_percent = 0
            
            self.db.save_checkout_evidence(plate, face_img, plate_img)

            if is_valid:
                self.db.update_checkout(record_id)
                self.log_message(f"XE RA HỢP LỆ: {plate}", "#3498db")
                self.log_message(f"Xác thực: {match_percent}% (Chính chủ)", "white")
                self.log_message(f"--------------------------------------------------")
                self.play_sound("success")
            else:
                self.log_message(f"CẢNH BÁO: XE {plate} KHÁC NGƯỜI GỬI!", "red")
                self.log_message(f"Độ khớp thấp: {match_percent}%", "orange")
                self.log_message(f"--------------------------------------------------")
                self.play_sound("error")
                self.show_comparison_dialog(face_img, saved_face_img, plate, match_percent, record_id)
    
    def handle_ai_error(self, err):
        self.set_buttons_state(True)
        self.log_message(f"{err}", "red")
        self.log_message(f"--------------------------------------------------")
        self.play_sound("error")

    def show_comparison_dialog(self, current, saved, plate, percent, record_id):
        dlg = SecurityDialog(self, current, saved, plate, percent)
        result = dlg.exec_()
        if result == QDialog.Accepted:
            self.db.update_checkout(record_id)
            self.log_message(f"BẢO VỆ ĐÃ DUYỆT XE: {plate}", "yellow")
            self.log_message(f"--------------------------------------------------")
            self.play_sound("success")
        else:
            self.log_message(f"ĐÃ TỪ CHỐI XE RA: {plate}", "red")
            self.log_message(f"--------------------------------------------------")

    def load_manual_images(self):
        if self.is_manual_mode:
            self.timer.start(30)
            self.is_manual_mode = False
            self.btn_manual.setText('Nhập ảnh thủ công')
            self.btn_manual.setStyleSheet("background-color: #2980b9; color: white;")
            self.log_message("Đã quay lại chế độ Camera Live.", "blue")
            self.log_message(f"--------------------------------------------------")
            return

        self.log_message("\n----------- CHẾ ĐỘ NHẬP ẢNH THỦ CÔNG ------------")
        self.timer.stop()
        fname_plate, _ = QFileDialog.getOpenFileName(self, 'Chọn ảnh BIỂN SỐ', '.', 'Image files (*.jpg *.png *.jpeg)')
        if not fname_plate:
            self.timer.start(30)
            return

        fname_face, _ = QFileDialog.getOpenFileName(self, 'Chọn ảnh KHUÔN MẶT', '.', 'Image files (*.jpg *.png *.jpeg)')
        if not fname_face:
            self.timer.start(30)
            return

        self.current_frame_plate = cv2.imread(fname_plate)
        self.current_frame_face = cv2.imread(fname_face)

        if self.current_frame_plate is None or self.current_frame_face is None:
            self.log_message("Lỗi: Không đọc được file ảnh.", "red")
            self.log_message(f"--------------------------------------------------")
            self.timer.start(30)
            return

        self.display_image(self.current_frame_plate, self.cam_plate)
        self.display_image(self.current_frame_face, self.cam_face)
        self.is_manual_mode = True
        self.btn_manual.setText('Quay lại Camera Live')
        self.btn_manual.setStyleSheet("background-color: #7f8c8d; color: white;")
        self.log_message("Đã tải ảnh xong. Hãy bấm Check-in/Check-out.", "green")
        self.log_message(f"--------------------------------------------------")

    def swap_cameras(self):
        if self.single_mode: return
        self.timer.stop()
        self.cap_face.release()
        self.cap_plate.release()
        self.face_cam_id, self.plate_cam_id = self.plate_cam_id, self.face_cam_id
        self.cap_face = cv2.VideoCapture(self.face_cam_id)
        self.cap_plate = cv2.VideoCapture(self.plate_cam_id)
        self.timer.start(30)

    def log_message(self, msg, color="white"):
        if color == "black": color = "white"
        self.log_box.append(f"<span style='color:{color}; font-weight:bold;'>{msg}</span>")
        self.log_box.verticalScrollBar().setValue(self.log_box.verticalScrollBar().maximum())
        
    def play_sound(self, type="success"):
        path = "sounds/success.wav" if type == "success" else "sounds/error.wav"
        if os.path.exists(path): QSound.play(path)

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap_face.isOpened(): self.cap_face.release()
        if hasattr(self, 'cap_plate') and self.cap_plate and self.cap_plate.isOpened(): 
            self.cap_plate.release()
        self.db.close()
        event.accept()

if __name__ == '__main__':
    if not os.path.exists("images/checkin"): os.makedirs("images/checkin")
    if not os.path.exists("images/checkout"): os.makedirs("images/checkout")
    
    app = QApplication(sys.argv)
    ex = ParkingApp()
    sys.exit(app.exec_())