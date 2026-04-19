"""
Visualization module for Heart Disease ML Project
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, Any

def plot_target_distribution(df: pd.DataFrame, target_column: str = 'target',
                           save_path: str = None):
    """
    Vẽ biểu đồ phân bố lớp target

    Args:
        df: DataFrame gốc
        target_column: Tên cột target
        save_path: Đường dẫn lưu hình
    """
    plt.figure(figsize=(8, 6))

    # Đếm số lượng mỗi lớp
    target_counts = df[target_column].value_counts()
    labels = ['No Disease' if x == 0 else 'Disease' for x in target_counts.index]

    # Vẽ pie chart
    plt.pie(target_counts, labels=labels, autopct='%1.1f%%', startangle=90)
    plt.title('Target Variable Distribution')
    plt.axis('equal')  # Đảm bảo pie chart tròn

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Target distribution plot saved to {save_path}")

    plt.show()

def plot_numerical_histograms(df: pd.DataFrame, save_path: str = None):
    """
    Vẽ histogram cho các đặc trưng số

    Args:
        df: DataFrame gốc
        save_path: Đường dẫn lưu hình
    """
    # Lấy các cột số (trừ target)
    numerical_columns = df.select_dtypes(include=[np.number]).columns
    numerical_columns = [col for col in numerical_columns if col != 'target']

    n_cols = 3
    n_rows = (len(numerical_columns) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    fig.suptitle('Distribution of Numerical Features', fontsize=16)

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, col in enumerate(numerical_columns):
        row = i // n_cols
        col_pos = i % n_cols

        if row < n_rows and col_pos < n_cols:
            ax = axes[row, col_pos]
            df[col].hist(bins=30, ax=ax, edgecolor='black')
            ax.set_title(f'Distribution of {col}')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')

    # Ẩn các axes trống
    for i in range(len(numerical_columns), n_rows * n_cols):
        row = i // n_cols
        col_pos = i % n_cols
        if row < n_rows and col_pos < n_cols:
            axes[row, col_pos].set_visible(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Numerical histograms saved to {save_path}")

    plt.show()

def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = None):
    """
    Vẽ heatmap tương quan giữa các features

    Args:
        df: DataFrame gốc
        save_path: Đường dẫn lưu hình
    """
    # Tính correlation matrix
    corr_matrix = df.corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                fmt='.2f', square=True, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Heatmap')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation heatmap saved to {save_path}")

    plt.show()

def plot_categorical_distributions(df: pd.DataFrame, save_path: str = None):
    """
    Vẽ biểu đồ phân bố cho các biến categorical

    Args:
        df: DataFrame gốc
        save_path: Đường dẫn lưu hình
    """
    # Lấy các cột categorical (không phải số hoặc ít unique values)
    categorical_columns = []
    for col in df.columns:
        if col != 'target':
            if df[col].dtype == 'object' or df[col].nunique() <= 10:
                categorical_columns.append(col)

    if not categorical_columns:
        print("No categorical columns found for plotting.")
        return

    n_cols = 3
    n_rows = (len(categorical_columns) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    fig.suptitle('Distribution of Categorical Features', fontsize=16)

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, col in enumerate(categorical_columns):
        row = i // n_cols
        col_pos = i % n_cols

        if row < n_rows and col_pos < n_cols:
            ax = axes[row, col_pos]
            value_counts = df[col].value_counts()
            value_counts.plot(kind='bar', ax=ax, edgecolor='black')
            ax.set_title(f'Distribution of {col}')
            ax.set_xlabel(col)
            ax.set_ylabel('Count')
            ax.tick_params(axis='x', rotation=45)

    # Ẩn các axes trống
    for i in range(len(categorical_columns), n_rows * n_cols):
        row = i // n_cols
        col_pos = i % n_cols
        if row < n_rows and col_pos < n_cols:
            axes[row, col_pos].set_visible(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Categorical distributions saved to {save_path}")

    plt.show()

def plot_feature_vs_target(df: pd.DataFrame, target_column: str = 'target',
                          save_path: str = None):
    """
    Vẽ biểu đồ mối quan hệ giữa features và target

    Args:
        df: DataFrame gốc
        target_column: Tên cột target
        save_path: Đường dẫn lưu hình
    """
    numerical_columns = df.select_dtypes(include=[np.number]).columns
    numerical_columns = [col for col in numerical_columns if col != target_column]

    n_cols = 3
    n_rows = (len(numerical_columns) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    fig.suptitle('Feature vs Target Relationship', fontsize=16)

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, col in enumerate(numerical_columns):
        row = i // n_cols
        col_pos = i % n_cols

        if row < n_rows and col_pos < n_cols:
            ax = axes[row, col_pos]

            # Box plot cho mỗi lớp target
            df.boxplot(column=col, by=target_column, ax=ax)
            ax.set_title(f'{col} by Target')
            ax.set_xlabel('Target')
            ax.set_ylabel(col)

    # Ẩn các axes trống
    for i in range(len(numerical_columns), n_rows * n_cols):
        row = i // n_cols
        col_pos = i % n_cols
        if row < n_rows and col_pos < n_cols:
            axes[row, col_pos].set_visible(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature vs target plot saved to {save_path}")

    plt.show()

def create_all_visualizations(df: pd.DataFrame, target_column: str = 'target',
                            save_dir: str = 'reports/figures/'):
    """
    Tạo tất cả các biểu đồ EDA

    Args:
        df: DataFrame gốc
        target_column: Tên cột target
        save_dir: Thư mục lưu hình
    """
    print("Creating exploratory data analysis visualizations...")

    # 1. Target distribution
    plot_target_distribution(df, target_column,
                           f"{save_dir}target_distribution.png")

    # 2. Numerical histograms
    plot_numerical_histograms(df, f"{save_dir}numerical_histograms.png")

    # 3. Correlation heatmap
    plot_correlation_heatmap(df, f"{save_dir}correlation_heatmap.png")

    # 4. Categorical distributions
    plot_categorical_distributions(df, f"{save_dir}categorical_distributions.png")

    # 5. Feature vs target
    plot_feature_vs_target(df, target_column,
                         f"{save_dir}feature_vs_target.png")

    print("All EDA visualizations created successfully!")