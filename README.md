# HƯỚNG DẪN CÀI ĐẶT HỆ THỐNG AI PARKING (MACBOOK)

Tài liệu này hướng dẫn cài đặt và chạy hệ thống **Quản lý Bãi xe Thông minh (AI Parking)** trên hệ điều hành MacOS.

## 1. Yêu cầu hệ thống (Prerequisites)

Để hệ thống hoạt động ổn định, cần chuẩn bị các thiết bị và phần mềm sau:

### Phần cứng

- **Máy tính:**
  - Khuyên dùng **MacBook chip Apple Silicon (M1, M2, M3...)** để tận dụng sức mạnh xử lý AI.
  - _Lưu ý:_ Nếu dùng MacBook chip Intel cũ, cần tắt chế độ GPU (xem mục _4. Cấu hình Code_).
- **Camera:** Hệ thống yêu cầu 2 luồng camera:
  - **Camera 1 (Khuôn mặt):** Webcam có sẵn của MacBook.
  - **Camera 2 (Biển số):** **iPhone** (Sử dụng tính năng _Continuity Camera_).
  - _Yêu cầu kết nối:_ iPhone (iOS 16+) và MacBook (macOS Ventura+) phải dùng chung iCloud, bật Bluetooth và Wifi.

### Phần mềm

- **Python:** Phiên bản **3.9** đến **3.11** (Khuyến nghị dùng bản **3.10**).
- **Hệ điều hành:** macOS Ventura trở lên (để hỗ trợ Continuity Camera).

---

## 2. Cấu trúc Thư mục

Trước khi cài đặt, hãy đảm bảo cây thư mục dự án được sắp xếp đúng như sau:

```text
AI_Parking_App/
├── main_app.py                   # File code chính của bạn
│
├── requirements.txt              # File cài đặt thư viện
│
├── README.md                     # File hướng dẫn cài đặt
│
├── parking.db                    # (Tự động tạo) Database SQLite
│
├── models/                       # [BẮT BUỘC TẠO]
│   └── license_plate_detector.pt # File model YOLO train nhận diện biển số
│
├── sounds/                       # [BẮT BUỘC TẠO]
│   ├── success.wav               # Âm thanh khi check-in/out thành công
│   └── error.wav                 # Âm thanh cảnh báo lỗi
│
└── images/                       # (Tự động tạo)
    ├── checkin/                  # Lưu ảnh xe vào
    └── checkout/                 # Lưu ảnh xe ra


```

## 3. Cài đặt Môi trường (Installation)

Mở **Terminal** tại thư mục dự án và thực hiện lần lượt các bước sau:

### Bước 1: Tạo môi trường ảo (Virtual Environment)

Tạo môi trường riêng biệt (thư mục ẩn `.venv`) để tránh xung đột thư viện:

```
# 1. Tạo môi trường ảo tên là '.venv'
python3 -m venv .venv

# 2. Kích hoạt môi trường ảo
source .venv/bin/activate
```

_(Sau khi kích hoạt, đầu dòng lệnh terminal sẽ có chữ `(.venv)`)_ .

### Bước 2: Cài đặt thư viện

Chạy lệnh sau để tải các gói cần thiết:

```
pip install -r requirements.txt
```

---

## 4. Cấu hình Code (Quan trọng)

Mở file `main_app.py` và tìm đến dòng khởi tạo **EasyOCR** (trong hàm `initModels`).

### Đối với MacBook M1/M2/M3 (Apple Silicon)

Giữ nguyên code mặc định để tận dụng khả năng xử lý của chip Apple **(gpu=True)** :

```
# Sử dụng GPU/MPS
self.ocr_reader = easyocr.Reader(['en'], gpu=True)
```

### Đối với MacBook Intel (Hoặc để tiết kiệm Pin)

Nếu bạn dùng máy Intel hoặc muốn tắt GPU để tránh nóng máy **(gpu=False)** :

```
# Chuyển sang chế độ CPU
self.ocr_reader = easyocr.Reader(['en'], gpu=False)
```

---

## 5. Hướng dẫn Chạy ứng dụng

### Bước 1: Kích hoạt Camera thông suốt (Continuity Camera) trên iPhone

Trước khi gắn iPhone, hãy đảm bảo cài đặt này đã được bật:

1. Vào **Cài đặt (Settings)** -> **Cài đặt chung (General)** .
2. Chọn **AirPlay & Handoff** .
3. Bật mục **Camera thông suốt (Continuity Camera)** .

### Bước 2: Chạy lệnh khởi động

Tại Terminal (đang ở trong môi trường `.venv`), chạy lệnh:

```
python main_app.py
```

> **⚠️ Lưu ý lần chạy đầu tiên:**
>
> - Hệ thống cần Internet để tải model `Facenet512` và `EasyOCR`. Quá trình này mất khoảng **1-5 phút** .
> - Khi macOS hỏi quyền truy cập Camera/Microphone, vui lòng chọn **Allow (Cho phép)** .
