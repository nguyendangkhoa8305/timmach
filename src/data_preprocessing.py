"""
Data preprocessing module for Heart Disease ML Project
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import os
from src.utils import check_file_exists

def load_data(file_path: str = 'data/heart.csv') -> pd.DataFrame:
    """
    Đọc dữ liệu từ file CSV

    Args:
        file_path: Đường dẫn đến file dữ liệu

    Returns:
        DataFrame chứa dữ liệu

    Raises:
        FileNotFoundError: Nếu file không tồn tại
        ValueError: Nếu dữ liệu không hợp lệ
    """
    if not check_file_exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        raise ValueError(f"Error loading data from {file_path}: {e}")

def validate_columns(df: pd.DataFrame, required_columns: list) -> None:
    """
    Kiểm tra các cột bắt buộc có tồn tại không

    Args:
        df: DataFrame cần kiểm tra
        required_columns: Danh sách cột bắt buộc

    Raises:
        ValueError: Nếu thiếu cột bắt buộc
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    print("All required columns are present.")

def check_data_quality(df: pd.DataFrame) -> None:
    """
    Kiểm tra chất lượng dữ liệu: missing values, duplicates, etc.

    Args:
        df: DataFrame cần kiểm tra
    """
    print("\n=== DATA QUALITY CHECK ===")

    # Kiểm tra shape
    print(f"Dataset shape: {df.shape}")

    # Kiểm tra data types
    print("\nData types:")
    print(df.dtypes)

    # Kiểm tra missing values
    missing_values = df.isnull().sum()
    print(f"\nMissing values per column:\n{missing_values}")

    # Kiểm tra duplicates
    duplicates = df.duplicated().sum()
    print(f"\nNumber of duplicate rows: {duplicates}")

    # Thống kê mô tả
    print("\nDescriptive statistics:")
    print(df.describe())

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xử lý missing values trong dataset

    Args:
        df: DataFrame gốc

    Returns:
        DataFrame sau khi xử lý missing values
    """
    print("\n=== HANDLING MISSING VALUES ===")

    # Tính số missing values
    missing_before = df.isnull().sum().sum()
    print(f"Total missing values before: {missing_before}")

    if missing_before > 0:
        # Sử dụng SimpleImputer để điền missing values
        # Với dữ liệu số: điền mean
        # Với dữ liệu categorical: điền most_frequent
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(exclude=[np.number]).columns

        # Xử lý cột số
        if len(numeric_columns) > 0:
            numeric_imputer = SimpleImputer(strategy='mean')
            df[numeric_columns] = numeric_imputer.fit_transform(df[numeric_columns])

        # Xử lý cột categorical
        if len(categorical_columns) > 0:
            categorical_imputer = SimpleImputer(strategy='most_frequent')
            df[categorical_columns] = categorical_imputer.fit_transform(df[categorical_columns])

        missing_after = df.isnull().sum().sum()
        print(f"Total missing values after: {missing_after}")
    else:
        print("No missing values found.")

    return df

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Loại bỏ các hàng trùng lặp

    Args:
        df: DataFrame gốc

    Returns:
        DataFrame sau khi loại bỏ duplicates
    """
    print("\n=== REMOVING DUPLICATES ===")

    duplicates_before = df.duplicated().sum()
    print(f"Duplicate rows before: {duplicates_before}")

    if duplicates_before > 0:
        df = df.drop_duplicates()
        print(f"Duplicate rows after: {df.duplicated().sum()}")
        print(f"Dataset shape after removing duplicates: {df.shape}")

    return df

def split_data(df: pd.DataFrame, target_column: str = 'target', test_size: float = 0.2,
               random_state: int = 42):
    """
    Tách dữ liệu thành train và test set

    Args:
        df: DataFrame gốc
        target_column: Tên cột target
        test_size: Tỷ lệ test set
        random_state: Random state cho reproducibility

    Returns:
        X_train, X_test, y_train, y_test
    """
    print("\n=== SPLITTING DATA ===")

    # Tách features và target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")

    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Train set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")

    return X_train, X_test, y_train, y_test

def scale_data(X_train: pd.DataFrame, X_test: pd.DataFrame,
               columns_to_scale: list = None) -> tuple:
    """
    Chuẩn hóa dữ liệu bằng StandardScaler

    Args:
        X_train: Training features
        X_test: Test features
        columns_to_scale: Danh sách cột cần scale (None = tất cả cột số)

    Returns:
        X_train_scaled, X_test_scaled, scaler
    """
    print("\n=== SCALING DATA ===")

    if columns_to_scale is None:
        # Scale tất cả cột số
        columns_to_scale = X_train.select_dtypes(include=[np.number]).columns.tolist()

    print(f"Columns to scale: {columns_to_scale}")

    # Khởi tạo scaler
    scaler = StandardScaler()

    # Fit trên train set và transform cả train và test
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[columns_to_scale] = scaler.fit_transform(X_train[columns_to_scale])
    X_test_scaled[columns_to_scale] = scaler.transform(X_test[columns_to_scale])

    print("Data scaling completed.")

    return X_train_scaled, X_test_scaled, scaler

def preprocess_data(file_path: str = 'data/heart.csv', target_column: str = 'target',
                   test_size: float = 0.2, scale_features: bool = True) -> tuple:
    """
    Pipeline tiền xử lý dữ liệu hoàn chỉnh

    Args:
        file_path: Đường dẫn file dữ liệu
        target_column: Tên cột target
        test_size: Tỷ lệ test set
        scale_features: Có scale features không

    Returns:
        X_train, X_test, y_train, y_test, scaler (None nếu không scale)
    """
    print("Starting data preprocessing pipeline...")

    # Load data
    df = load_data(file_path)

    # Validate columns
    required_columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    validate_columns(df, required_columns)

    # Check data quality
    check_data_quality(df)

    # Handle missing values
    df = handle_missing_values(df)

    # Remove duplicates
    df = remove_duplicates(df)

    # Split data
    X_train, X_test, y_train, y_test = split_data(df, target_column, test_size)

    # Scale data if requested
    scaler = None
    if scale_features:
        X_train, X_test, scaler = scale_data(X_train, X_test)

    print("Data preprocessing completed successfully!")

    return X_train, X_test, y_train, y_test, scaler