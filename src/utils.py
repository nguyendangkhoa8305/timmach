"""
Utility functions for the Heart Disease ML Project
"""

import os
import pandas as pd
from typing import Dict, Any

def create_directories():
    """
    Tạo các thư mục cần thiết nếu chưa tồn tại
    """
    directories = [
        'data',
        'reports',
        'reports/figures',
        'models'
    ]

    for dir_path in directories:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Created directory: {dir_path}")

def save_dataframe_to_csv(df: pd.DataFrame, file_path: str):
    """
    Lưu DataFrame thành file CSV

    Args:
        df: DataFrame cần lưu
        file_path: Đường dẫn file đích
    """
    try:
        df.to_csv(file_path, index=False)
        print(f"DataFrame saved to {file_path}")
    except Exception as e:
        print(f"Error saving DataFrame to {file_path}: {e}")

def save_dataframe_to_excel(df: pd.DataFrame, file_path: str):
    """
    Lưu DataFrame thành file Excel

    Args:
        df: DataFrame cần lưu
        file_path: Đường dẫn file đích
    """
    try:
        df.to_excel(file_path, index=False)
        print(f"DataFrame saved to {file_path}")
    except Exception as e:
        print(f"Error saving DataFrame to {file_path}: {e}")

def save_text_to_file(text: str, file_path: str):
    """
    Lưu chuỗi text thành file

    Args:
        text: Nội dung cần lưu
        file_path: Đường dẫn file đích
    """
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"Text saved to {file_path}")
    except Exception as e:
        print(f"Error saving text to {file_path}: {e}")

def format_metrics_dict(metrics_dict: Dict[str, Any]) -> str:
    """
    Format dictionary các metrics thành chuỗi dễ đọc

    Args:
        metrics_dict: Dictionary chứa các metrics

    Returns:
        Chuỗi đã format
    """
    formatted = ""
    for key, value in metrics_dict.items():
        if isinstance(value, float):
            formatted += f"{key}: {value:.4f}\n"
        else:
            formatted += f"{key}: {value}\n"
    return formatted

def check_file_exists(file_path: str) -> bool:
    """
    Kiểm tra file có tồn tại không

    Args:
        file_path: Đường dẫn file cần kiểm tra

    Returns:
        True nếu file tồn tại, False nếu không
    """
    exists = os.path.exists(file_path)
    if not exists:
        print(f"Warning: File {file_path} does not exist")
    return exists