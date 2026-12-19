# Hệ Thống Phiên Dịch Ngôn Ngữ Ký Hiệu Tiếng Việt (VSL) & Chuyển Thành Giọng Nói (TTS)

Ứng dụng desktop thời gian thực xây dựng bằng Python, hỗ trợ nhận diện ngôn ngữ ký hiệu tiếng Việt (chữ cái, chữ số, từ vựng động 1–2 tay và dấu thanh tiếng Việt) qua webcam, tự động ghép từ/dấu chuẩn Unicode NFC, chuẩn hóa cú pháp VSL sang tiếng Việt và phát âm thành giọng nói.

---

## Tính năng chính

* **Nhận diện ký hiệu tĩnh (Chữ cái & Số đếm):**
  * Nhận diện bảng chữ cái tiếng Việt (`A–Y`, `Đ`, `DAU_MU`, `DAU_MOC`, `DAU_TRANG`, `SPACE`) và chữ số (`0–9`) từ vector đặc trưng 63 chiều.
  * Chuyển đổi nhanh giữa chế độ **Chữ cái + Từ động** và **Số đếm (0–9)** bằng phím `N` hoặc `Tab`.
* **Nhận diện từ vựng động (1 tay & 2 tay):**
  * Phân đoạn chuyển động tự động bằng `MotionSegmenter` kết hợp làm mượt khớp tay (`LandmarkSmoother`).
  * Hỗ trợ các từ giao tiếp phổ biến (*Xin chào, Cảm ơn, Xin lỗi, Tạm biệt, Tên là, Tuổi, Bạn, Mình, Vui, Buồn, Hạnh phúc, Thất vọng, Thoải mái, Khó chịu, Bao nhiêu, Gì...*) với vector đặc trưng 469 chiều.
* **Nhận diện & ghép 5 dấu thanh tiếng Việt (Sắc, Huyền, Hỏi, Ngã, Nặng):**
  * Sử dụng máy trạng thái độc lập `ToneStrokeRecorder` (`IDLE` $\rightarrow$ `ARMED` $\rightarrow$ `DRAWING`) theo dõi quỹ đạo đầu ngón út (khớp 20), tách biệt hoàn toàn với `MotionSegmenter` và ký hiệu chữ tĩnh (`I`, `Y`).
  * Kết hợp phân loại bằng mô hình học máy đã huấn luyện và kiểm chứng hình học quỹ đạo để phân biệt chính xác cả 5 dấu thanh.
* **Xử lý tiếng Việt & Phát âm (TTS):**
  * Tự động đặt dấu thanh đúng vị trí nguyên âm và chuẩn hóa Unicode `NFC` (`src/utils/vietnamese_engine.py`).
  * Chuẩn hóa trật tự cú pháp câu VSL sang tiếng Việt tự nhiên.
  * Đọc văn bản tiếng Việt bằng `gTTS` + `pygame` (tự động dự phòng offline bằng `pyttsx3`).

---

## Công nghệ & Mô hình sử dụng

| Thành phần | Công nghệ / Thuật toán |
| :--- | :--- |
| **Ngôn ngữ** | Python 3.11 |
| **Thị giác máy tính** | OpenCV, MediaPipe Hands (21 điểm khớp bàn tay) |
| **Giao diện (GUI)** | CustomTkinter, Pillow (PIL) |
| **Mô hình tĩnh** | `RandomForestClassifier` (`saved_models/static_model.pkl`, 37 lớp, 63 đặc trưng) |
| **Mô hình động & dấu thanh** | `CalibratedClassifierCV` + `StandardScaler` (`saved_models/dynamic_model.pkl`, 26 lớp, 469 đặc trưng) |
| **Âm thanh (TTS)** | `gTTS`, `pygame`, `pyttsx3` |

---

## Hướng dẫn cài đặt và chạy chương trình

### 1. Thiết lập môi trường
1. **Tạo cấu trúc và các tệp trong project** (hoặc clone repository về máy).
2. **Tạo môi trường ảo:**
   ```bash
   python -m venv venv

3. **Kích hoạt môi trưởng ảo:**
venv\Scripts\activate

4. **Cài đặt thư viện**
pip install -r requirements.txt

5. **Chạy chương trình**
python app_gui.py



## Cấu trúc thư mục

```text
project_datn/
├── app_gui.py                      # Ứng dụng giao diện chính (GUI + Pipeline nhận diện)
├── labels_config.json              # Cấu hình ánh xạ nhãn tĩnh, động và dấu thanh
├── saved_models/
│   ├── static_model.pkl            # Mô hình nhận diện ký hiệu tĩnh
│   ├── dynamic_model.pkl           # Mô hình nhận diện từ động & dấu thanh
│   ├── dynamic_scaler.pkl          # Bộ chuẩn hóa đặc trưng động
│   ├── dynamic_meta.json           # Metadata số tay và cấu hình dữ liệu động
│   └── user_adaptive_prototypes.npz
├── data/
│   └── processed/
│       └── dynamic_data/           # Dữ liệu chuỗi tọa độ đã tiền xử lý theo từng lớp
└── src/
    ├── preprocessing/
    │   ├── normalizer.py           # Trích xuất & chuẩn hóa đặc trưng tĩnh (63 chiều)
    │   └── dynamic_features.py     # LandmarkSmoother, MotionSegmenter, đặc trưng động (469 chiều)
    ├── models/
    │   └── train_dynamic.py        # Script huấn luyện lại mô hình động
    └── utils/
        ├── helpers.py              # Khởi tạo camera, MediaPipe, đọc cấu hình
        └── vietnamese_engine.py    # Ghép dấu tiếng Việt (NFC) & chuẩn hóa cú pháp VSL



