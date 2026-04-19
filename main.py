"""
Main script for Heart Disease ML Project
"""

import pandas as pd
from src import data_preprocessing, train_models, evaluate_models, visualize, utils
import os

def main():
    """
    Main pipeline cho dự án ML dự đoán bệnh tim
    """
    print("=== HEART DISEASE PREDICTION ML PROJECT ===")
    print("Starting the complete ML pipeline...\n")

    try:
        # 1. Tạo thư mục cần thiết
        print("Step 1: Creating directories...")
        utils.create_directories()

        # 2. Tiền xử lý dữ liệu
        print("\nStep 2: Data preprocessing...")
        X_train, X_test, y_train, y_test, scaler = data_preprocessing.preprocess_data(
            file_path='data/heart.csv',
            target_column='target',
            test_size=0.2,
            scale_features=True  # Scale cho Logistic Regression và KNN
        )

        # Load raw data cho visualization
        raw_df = data_preprocessing.load_data('data/heart.csv')

        # 3. Visualization EDA
        print("\nStep 3: Creating EDA visualizations...")
        visualize.create_all_visualizations(raw_df, target_column='target')

        # 4. Train models
        print("\nStep 4: Training models...")
        models = train_models.train_models(X_train, y_train, tune_hyperparams=True)

        # 5. Evaluate models
        print("\nStep 5: Evaluating models...")
        results_df = evaluate_models.evaluate_all_models(
            models, X_test, y_test, save_dir='reports/figures/'
        )

        # 6. Plot metrics comparison
        print("\nStep 6: Creating metrics comparison plot...")
        evaluate_models.plot_metrics_comparison(
            results_df, save_path='reports/figures/metrics_comparison.png'
        )

        # 7. Save results
        print("\nStep 7: Saving results...")
        utils.save_dataframe_to_csv(results_df, 'reports/model_comparison.csv')
        utils.save_dataframe_to_excel(results_df, 'reports/model_comparison.xlsx')

        # 8. Find best model and save it
        print("\nStep 8: Saving best model...")
        best_model_row = results_df.loc[results_df['f1_score'].idxmax()]
        best_model_name = best_model_row['model']
        best_model = models[best_model_name]

        train_models.save_best_model(best_model, best_model_name)

        # 9. Create summary report
        print("\nStep 9: Creating summary report...")
        create_summary_report(results_df, best_model_name, raw_df.shape[0])

        print("\n=== PIPELINE COMPLETED SUCCESSFULLY ===")
        print("Check the 'reports/' directory for all results and visualizations.")

    except Exception as e:
        print(f"Error in main pipeline: {e}")
        raise

def create_summary_report(results_df: pd.DataFrame, best_model_name: str, dataset_size: int):
    """
    Tạo báo cáo tóm tắt

    Args:
        results_df: DataFrame kết quả các mô hình
        best_model_name: Tên mô hình tốt nhất
        dataset_size: Kích thước dataset
    """
    summary = f"""
HEART DISEASE PREDICTION PROJECT - SUMMARY REPORT
================================================

Dataset Information:
- Total samples: {dataset_size}
- Training samples: {int(dataset_size * 0.8)}
- Test samples: {int(dataset_size * 0.2)}

Models Evaluated:
{', '.join(results_df['model'].tolist())}

Best Model: {best_model_name}

Model Performance Summary:
{results_df.to_string(index=False)}

Key Findings:
- The best performing model is {best_model_name} with F1-score of {results_df.loc[results_df['model'] == best_model_name, 'f1_score'].values[0]:.4f}
- This model achieved an accuracy of {results_df.loc[results_df['model'] == best_model_name, 'accuracy'].values[0]:.4f}

Analysis:
1. Random Forest (Ensemble Learning) generally performs well due to its ability to handle complex relationships
2. Logistic Regression provides good interpretability but may underperform on non-linear relationships
3. Decision Tree can overfit but performs well when tuned properly
4. KNN requires proper scaling and neighbor selection

Recommendations:
- Use {best_model_name} for production deployment
- Consider hyperparameter tuning for better performance
- Monitor model performance on new data regularly
- Consider ensemble methods for improved robustness

Files Generated:
- Model comparison: reports/model_comparison.csv, reports/model_comparison.xlsx
- Visualizations: reports/figures/
- Best model: models/best_model.pkl
"""

    utils.save_text_to_file(summary, 'reports/summary.txt')

if __name__ == "__main__":
    main()