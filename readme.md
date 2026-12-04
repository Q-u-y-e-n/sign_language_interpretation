## chạy proejct:
python test_realtime_vietnamese.py

## kích họat môi trường ảo 

.venv\Scripts\Activate

## train lại mô hình tĩnh
python src/models/train_dynamic.py

## train lại mô hình động

## Train mô hình động 2 tay
python src/data_collection/collect_dynamic_2hands.py

## lưu mô hình





# Hệ Thống Nhận Diện Ngôn Ngữ Ký Hiệu Tiếng Việt (QIPEDC 2020)

Hệ thống nhận diện chữ cái tĩnh và nét vẽ dấu thanh động hỗ trợ người khiếm thính giao tiếp.

## Cấu Trúc Dự Án
- `data/`: Chứa dữ liệu thu thập (video gốc .mp4, landmarks .npy và file CSV).
- `saved_models/`: Chứa các mô hình đã huấn luyện (.pkl).
- `src/preprocessing/`: Chuẩn hóa tọa độ và nội suy chuỗi cử chỉ.
- `src/utils/`: Bộ quy tắc ghép vần tiếng Việt Unicode và vẽ UI.
- `src/data_collection/`: Scripts thu thập dữ liệu tĩnh và động.
- `src/models/`: Scripts huấn luyện Random Forest và MLP.
- `test_realtime_vietnamese.py`: Ứng dụng chạy nhận diện camera thời gian thực.

## Hướng Dẫn Sử Dụng
1. **Thu thập chữ cái tĩnh**:
   ```bash
   python src/data_collection/collect_static.py

2. **thu thập chữ động 2 tay**
python src/data_collection/collect_dynamic_2hands.py

3. **Huấn luyện mô hình**
python src/models/train_dynamic.py

 ## cài thư viện thêm : pip install pyttsx3 customtkinter pillow

 ## chạy giao diện
 python app_gui.py
 pip install gTTS pygame

 ## train lại mô hình động
 python src/models/train_dynamic.py --data-dir "data\processed\dynamic_data"