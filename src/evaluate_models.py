"""
Model evaluation module for Heart Disease ML Project
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Tuple

def calculate_metrics(y_true, y_pred, y_prob=None) -> Dict[str, float]:
    """
    Tính các metrics đánh giá mô hình

    Args:
        y_true: Giá trị thực
        y_pred: Giá trị dự đoán
        y_prob: Xác suất dự đoán (cho AUC)

    Returns:
        Dictionary các metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1_score': f1_score(y_true, y_pred, average='binary')
    }

    # Tính AUC nếu có probability
    if y_prob is not None:
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            metrics['auc'] = auc(fpr, tpr)
        except Exception as e:
            print(f"Warning: Could not calculate AUC: {e}")
            metrics['auc'] = None
    else:
        metrics['auc'] = None

    return metrics

def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: str = None):
    """
    Vẽ confusion matrix

    Args:
        y_true: Giá trị thực
        y_pred: Giá trị dự đoán
        model_name: Tên mô hình
        save_path: Đường dẫn lưu hình (None = không lưu)
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.show()

def plot_roc_curve(y_true, y_prob, model_name: str, save_path: str = None):
    """
    Vẽ ROC curve

    Args:
        y_true: Giá trị thực
        y_prob: Xác suất dự đoán
        model_name: Tên mô hình
        save_path: Đường dẫn lưu hình (None = không lưu)
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")

    plt.show()

def plot_multiple_roc_curves(models_dict: Dict[str, Any], X_test, y_test,
                            save_path: str = None):
    """
    Vẽ ROC curves cho nhiều mô hình trên cùng một hình

    Args:
        models_dict: Dictionary các mô hình
        X_test: Test features
        y_test: Test target
        save_path: Đường dẫn lưu hình
    """
    plt.figure(figsize=(10, 8))

    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']

    for i, (model_name, model) in enumerate(models_dict.items()):
        try:
            # Dự đoán probability
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                # Nếu không có predict_proba, dùng decision_function
                y_prob = model.decision_function(X_test)

            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            plt.plot(fpr, tpr, color=colors[i % len(colors)], lw=2,
                    label=f'{model_name} (AUC = {roc_auc:.2f})')

        except Exception as e:
            print(f"Warning: Could not plot ROC for {model_name}: {e}")
            continue

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc="lower right")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multiple ROC curves saved to {save_path}")

    plt.show()

def evaluate_single_model(model, model_name: str, X_test, y_test,
                         save_dir: str = 'reports/figures/') -> Dict[str, float]:
    """
    Đánh giá một mô hình

    Args:
        model: Mô hình cần đánh giá
        model_name: Tên mô hình
        X_test: Test features
        y_test: Test target
        save_dir: Thư mục lưu hình

    Returns:
        Dictionary các metrics
    """
    print(f"\n=== Evaluating {model_name} ===")

    # Dự đoán
    y_pred = model.predict(X_test)

    # Tính probability nếu có
    y_prob = None
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_prob = model.decision_function(X_test)

    # Tính metrics
    metrics = calculate_metrics(y_test, y_pred, y_prob)

    # In kết quả
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    if metrics['auc'] is not None:
        print(f"AUC: {metrics['auc']:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

    # Vẽ confusion matrix
    cm_path = f"{save_dir}confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plot_confusion_matrix(y_test, y_pred, model_name, cm_path)

    # Vẽ ROC curve nếu có probability
    if y_prob is not None:
        roc_path = f"{save_dir}roc_curve_{model_name.lower().replace(' ', '_')}.png"
        plot_roc_curve(y_test, y_prob, model_name, roc_path)

    return metrics

def evaluate_all_models(models_dict: Dict[str, Any], X_test, y_test,
                       save_dir: str = 'reports/figures/') -> pd.DataFrame:
    """
    Đánh giá tất cả mô hình và tạo bảng so sánh

    Args:
        models_dict: Dictionary các mô hình
        X_test: Test features
        y_test: Test target
        save_dir: Thư mục lưu hình

    Returns:
        DataFrame chứa kết quả so sánh
    """
    print("Evaluating all models...")

    results = []

    for model_name, model in models_dict.items():
        metrics = evaluate_single_model(model, model_name, X_test, y_test, save_dir)
        metrics['model'] = model_name
        results.append(metrics)

    # Tạo DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df[['model', 'accuracy', 'precision', 'recall', 'f1_score', 'auc']]

    # Vẽ ROC curves so sánh
    roc_compare_path = f"{save_dir}roc_curves_comparison.png"
    plot_multiple_roc_curves(models_dict, X_test, y_test, roc_compare_path)

    return results_df

def plot_metrics_comparison(results_df: pd.DataFrame, save_path: str = None):
    """
    Vẽ biểu đồ so sánh các metrics giữa các mô hình

    Args:
        results_df: DataFrame kết quả
        save_path: Đường dẫn lưu hình
    """
    # Chuẩn bị data
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
    plot_data = results_df.melt(id_vars=['model'], value_vars=metrics_to_plot,
                               var_name='metric', value_name='score')

    plt.figure(figsize=(12, 8))
    sns.barplot(data=plot_data, x='metric', y='score', hue='model')
    plt.title('Model Performance Comparison')
    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison plot saved to {save_path}")

    plt.show()