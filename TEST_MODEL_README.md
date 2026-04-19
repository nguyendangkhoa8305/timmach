# Cách Test Model Heart Disease Prediction

## Tổng quan
File `test_model.py` được tạo để demo cách sử dụng model đã được train để dự đoán bệnh tim cho bệnh nhân mới.

## Cách chạy

### 1. Chạy test với dữ liệu mẫu
```bash
cd heart_disease_ml_project
python test_model.py
```

### 2. Kết quả mẫu
```
============================================================
HEART DISEASE PREDICTION MODEL TESTING
============================================================
Model loaded successfully from models/best_model.pkl
Model type: VotingClassifier

Testing with 3 sample patients:

1. Patient A (High Risk)
------------------------------
Prediction: HEART DISEASE DETECTED
Confidence: 100.00%
Probability of Disease: 100.00%

Key features:
  age: 65, sex: 1, cp: 3, trestbps: 160, chol: 250, thalach: 120, oldpeak: 2.5

2. Patient B (Low Risk)
------------------------------
Prediction: NO HEART DISEASE
Confidence: 100.00%
Probability of Disease: 0.00%

Key features:
  age: 35, sex: 0, cp: 0, trestbps: 120, chol: 180, thalach: 180, oldpeak: 0.0

3. Patient C (Medium Risk)
------------------------------
Prediction: HEART DISEASE DETECTED
Confidence: 100.00%
Probability of Disease: 100.00%

Key features:
  age: 55, sex: 1, cp: 2, trestbps: 140, chol: 220, thalach: 150, oldpeak: 1.2
```

## Cách test với dữ liệu tùy chỉnh

### 1. Chạy script và chọn 'y' khi được hỏi
```bash
python test_model.py
# Chọn 'y' khi thấy: "Do you want to test with custom patient data? (y/n):"
```

### 2. Nhập thông tin bệnh nhân
Script sẽ yêu cầu nhập các thông tin sau:
- Age: Tuổi bệnh nhân
- Sex: Giới tính (0 = Nữ, 1 = Nam)
- Chest pain type: Loại đau ngực (0-3)
- Resting blood pressure: Huyết áp lúc nghỉ
- Cholesterol: Cholesterol
- Fasting blood sugar: Đường huyết lúc đói (0 = bình thường, 1 = cao)
- Resting ECG: ECG lúc nghỉ (0-2)
- Max heart rate: Nhịp tim tối đa
- Exercise induced angina: Đau ngực khi tập thể dục (0 = Không, 1 = Có)
- ST depression: Trầm cảm ST
- Slope: Độ dốc (0-2)
- Major vessels: Số mạch chính (0-3)
- Thalassemia: Thalassemia (1-3)

## Giải thích kết quả

### Prediction
- **NO HEART DISEASE**: Bệnh nhân không có dấu hiệu bệnh tim
- **HEART DISEASE DETECTED**: Phát hiện bệnh tim

### Confidence
- Độ tin cậy của dự đoán (0-100%)
- Với Voting Classifier, thường là 100% vì dùng hard voting

### Probability of Disease
- Xác suất mắc bệnh tim (0-100%)
- Với Voting Classifier hard voting, sẽ là 0% hoặc 100%

## Lưu ý kỹ thuật

### Warnings về feature names
Bạn có thể thấy warnings:
```
UserWarning: X does not have valid feature names, but [Model] was fitted with feature names
```
Đây là warning bình thường khi test với dữ liệu mới không có tên cột. Model vẫn hoạt động bình thường.

### Voting Classifier
Model tốt nhất là Voting Classifier với hard voting, nên không có `predict_proba`. Script tự động xử lý trường hợp này.

## Sử dụng trong code Python

```python
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load model
model = joblib.load('models/best_model.pkl')

# Chuẩn bị dữ liệu bệnh nhân mới
patient_data = {
    'age': 50,
    'sex': 1,
    'cp': 2,
    'trestbps': 140,
    'chol': 220,
    'fbs': 0,
    'restecg': 1,
    'thalach': 160,
    'exang': 0,
    'oldpeak': 1.0,
    'slope': 1,
    'ca': 1,
    'thal': 2
}

# Chuyển thành DataFrame
df = pd.DataFrame([patient_data])

# Scale features (quan trọng!)
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df)

# Dự đoán
prediction = model.predict(scaled_features)
print("Prediction:", "Heart Disease" if prediction[0] == 1 else "No Heart Disease")
```

## Files liên quan
- `models/best_model.pkl`: Model đã được train
- `test_model.py`: Script test model
- `reports/summary.txt`: Tóm tắt kết quả training
- `reports/model_comparison.csv`: Bảng so sánh các model