# Heart Disease Prediction ML Project

## Mô tả đề tài
Ứng dụng các thuật toán Machine Learning trong dự đoán bệnh tim từ dữ liệu lâm sàng. Đây là bài toán phân loại nhị phân để dự đoán bệnh nhân có mắc bệnh tim hay không dựa trên các chỉ số y tế.

## Cấu trúc thư mục
```
heart_disease_ml_project/
│
├── data/
│   ├── heart.csv                    # Dataset chính
│   └── data_dictionary.md           # Mô tả các cột dữ liệu
│
├── src/
│   ├── data_preprocessing.py        # Tiền xử lý dữ liệu
│   ├── train_models.py              # Huấn luyện mô hình
│   ├── evaluate_models.py           # Đánh giá mô hình
│   ├── visualize.py                 # Vẽ biểu đồ và hình ảnh
│   └── utils.py                     # Các hàm hỗ trợ
│
├── reports/
│   ├── figures/                     # Thư mục chứa các hình ảnh
│   ├── model_comparison.csv         # Bảng so sánh mô hình (CSV)
│   ├── model_comparison.xlsx        # Bảng so sánh mô hình (Excel)
│   └── summary.txt                  # Tóm tắt kết quả
│
├── main.py                          # File chính để chạy toàn bộ pipeline
├── requirements.txt                 # Danh sách thư viện cần thiết
└── README.md                        # Hướng dẫn này
```

## Hướng dẫn cài đặt và chạy

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Chuẩn bị dữ liệu
- Đặt file `heart.csv` vào thư mục `data/`
- Nếu chưa có file, tải dataset từ nguồn uy tín như Kaggle hoặc UCI Machine Learning Repository

### 3. Chạy project
```bash
python main.py
```

### 4. Kết quả
Sau khi chạy, các file kết quả sẽ được tạo trong thư mục `reports/`:
- Các biểu đồ trong `reports/figures/`
- Bảng so sánh mô hình trong `reports/model_comparison.csv` và `.xlsx`
- Tóm tắt trong `reports/summary.txt`

## Các mô hình được sử dụng
1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Random Forest (Ensemble Learning)

## Đánh giá mô hình
- Accuracy, Precision, Recall, F1-score
- Confusion Matrix
- ROC Curve và AUC score
- Biểu đồ so sánh giữa các mô hình

## Lưu ý
- Code được viết để dễ hiểu và phù hợp cho báo cáo môn học
- Có xử lý lỗi cơ bản và kiểm tra dữ liệu
- Tất cả hình ảnh được lưu tự động với tên rõ ràng