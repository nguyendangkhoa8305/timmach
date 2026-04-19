# Machine Learning Model Training Flowchart

## Tổng quan quy trình

```
1. Thu thập dữ liệu
   ├── Dataset: heart.csv
   └── Mô tả: data_dictionary.md

2. Khám phá dữ liệu (EDA)
   ├── Phân tích phân bố target
   ├── Histogram các features số
   ├── Heatmap tương quan
   ├── Phân tích categorical variables
   └── Mối quan hệ feature-target

3. Tiền xử lý dữ liệu
   ├── Kiểm tra missing values
   ├── Xử lý missing values (imputation)
   ├── Loại bỏ duplicates
   ├── Tách X và y
   ├── Chia train/test (80/20)
   └── Chuẩn hóa features (StandardScaler)

4. Chuẩn bị mô hình
   ├── Logistic Regression
   ├── Decision Tree
   ├── K-Nearest Neighbors
   ├── Random Forest (Ensemble)
   └── Voting Classifier (Bonus)

5. Huấn luyện mô hình
   ├── Train trên tập train
   ├── GridSearchCV để tối ưu tham số
   └── Cross-validation

6. Đánh giá mô hình
   ├── Accuracy, Precision, Recall, F1-score
   ├── Confusion Matrix
   ├── Classification Report
   ├── ROC Curve
   └── AUC Score

7. So sánh và lựa chọn
   ├── Bảng so sánh các metrics
   ├── Biểu đồ cột so sánh performance
   ├── ROC curves overlay
   └── Chọn mô hình tốt nhất (F1-score cao nhất)

8. Lưu trữ và triển khai
   ├── Lưu mô hình tốt nhất (joblib)
   ├── Xuất báo cáo (CSV, Excel)
   ├── Tạo visualizations
   └── Viết summary report
```

## Chi tiết từng bước

### Bước 1: Thu thập dữ liệu
- Input: file `heart.csv` từ thư mục `data/`
- Output: DataFrame pandas
- Validation: Kiểm tra các cột bắt buộc tồn tại

### Bước 2: EDA (Exploratory Data Analysis)
- **Target Distribution**: Pie chart phân bố lớp 0/1
- **Numerical Features**: Histogram cho age, trestbps, chol, thalach, oldpeak
- **Correlation Analysis**: Heatmap tương quan giữa tất cả features
- **Categorical Analysis**: Bar plots cho sex, cp, fbs, restecg, exang, slope, ca, thal
- **Feature-Target Relationship**: Box plots cho mỗi feature theo target

### Bước 3: Data Preprocessing
- **Missing Values**: Điền mean cho numerical, most_frequent cho categorical
- **Duplicates**: Loại bỏ các hàng trùng lặp
- **Train/Test Split**: Stratified split để giữ tỷ lệ lớp
- **Feature Scaling**: StandardScaler cho Logistic Regression và KNN

### Bước 4: Model Preparation
- **Logistic Regression**: Baseline model, cần scaling
- **Decision Tree**: Không cần scaling, interpretable
- **KNN**: Cần scaling, distance-based
- **Random Forest**: Ensemble method, robust
- **Voting Classifier**: Combine multiple models

### Bước 5: Model Training
- **Hyperparameter Tuning**: GridSearchCV cho Random Forest và KNN
- **Cross-validation**: 5-fold CV để đánh giá ổn định
- **Training**: Fit trên tập train đã xử lý

### Bước 6: Model Evaluation
- **Metrics Calculation**:
  - Accuracy: (TP + TN) / (TP + TN + FP + FN)
  - Precision: TP / (TP + FP)
  - Recall: TP / (TP + FN)
  - F1-score: 2 * Precision * Recall / (Precision + Recall)
  - AUC: Area Under ROC Curve
- **Confusion Matrix**: Visualize TP, FP, TN, FN
- **ROC Curve**: Plot TPR vs FPR

### Bước 7: Model Comparison
- **Tabular Comparison**: DataFrame với tất cả metrics
- **Visual Comparison**: Bar chart so sánh các metrics
- **ROC Overlay**: Tất cả ROC curves trên cùng plot
- **Best Model Selection**: Dựa trên F1-score cao nhất

### Bước 8: Results Export
- **Model Persistence**: Lưu best model với joblib
- **Reports**: CSV và Excel files
- **Visualizations**: PNG files trong reports/figures/
- **Summary**: Text report với key findings

## Dependencies

### Required Libraries
```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
openpyxl>=3.1.0
joblib>=1.3.0
```

### Installation
```bash
pip install -r requirements.txt
```

## Usage

### Run Complete Pipeline
```bash
python main.py
```

### Expected Outputs
- `reports/model_comparison.csv`: Bảng so sánh metrics
- `reports/model_comparison.xlsx`: Bảng Excel
- `reports/figures/`: Thư mục chứa tất cả visualizations
- `reports/summary.txt`: Báo cáo tóm tắt
- `models/best_model.pkl`: Mô hình tốt nhất đã lưu

## Notes for Report Writing

### Chương 4: Phương pháp nghiên cứu
- Mô tả dataset và preprocessing steps
- Giải thích các thuật toán ML được sử dụng
- Hình ảnh flowchart này có thể đưa vào phần này

### Chương 5: Kết quả và Thảo luận
- Trình bày bảng so sánh mô hình
- Phân tích performance của từng mô hình
- Giải thích tại sao mô hình nào tốt nhất
- Thảo luận về trade-offs giữa các metrics

### Phụ lục
- Đưa code quan trọng vào phụ lục
- Các biểu đồ và confusion matrix
- Classification reports chi tiết