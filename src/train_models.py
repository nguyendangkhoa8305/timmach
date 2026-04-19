"""
Model training module for Heart Disease ML Project
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV
import joblib
import os
from typing import Dict, Any

def create_logistic_regression(random_state: int = 42) -> LogisticRegression:
    """
    Tạo mô hình Logistic Regression

    Args:
        random_state: Random state cho reproducibility

    Returns:
        Mô hình Logistic Regression
    """
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    return model

def create_decision_tree(random_state: int = 42) -> DecisionTreeClassifier:
    """
    Tạo mô hình Decision Tree

    Args:
        random_state: Random state cho reproducibility

    Returns:
        Mô hình Decision Tree
    """
    model = DecisionTreeClassifier(random_state=random_state)
    return model

def create_knn(n_neighbors: int = 5) -> KNeighborsClassifier:
    """
    Tạo mô hình K-Nearest Neighbors

    Args:
        n_neighbors: Số neighbors

    Returns:
        Mô hình KNN
    """
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    return model

def create_random_forest(random_state: int = 42, n_estimators: int = 100) -> RandomForestClassifier:
    """
    Tạo mô hình Random Forest (Ensemble Learning)

    Args:
        random_state: Random state cho reproducibility
        n_estimators: Số cây trong forest

    Returns:
        Mô hình Random Forest
    """
    model = RandomForestClassifier(
        random_state=random_state,
        n_estimators=n_estimators,
        n_jobs=-1  # Sử dụng tất cả CPU cores
    )
    return model

def create_voting_classifier(models_dict: Dict[str, Any], voting: str = 'hard') -> VotingClassifier:
    """
    Tạo Voting Classifier từ các mô hình có sẵn

    Args:
        models_dict: Dictionary các mô hình đã train
        voting: 'hard' hoặc 'soft'

    Returns:
        Voting Classifier
    """
    estimators = list(models_dict.items())
    voting_clf = VotingClassifier(estimators=estimators, voting=voting)
    return voting_clf

def tune_random_forest_hyperparameters(X_train, y_train) -> RandomForestClassifier:
    """
    Tối ưu hyperparameters cho Random Forest bằng GridSearchCV

    Args:
        X_train: Training features
        y_train: Training target

    Returns:
        Best Random Forest model
    """
    print("Tuning Random Forest hyperparameters...")

    # Định nghĩa parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    # Khởi tạo model
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    # Grid search
    grid_search = GridSearchCV(
        rf, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_

def tune_knn_hyperparameters(X_train, y_train) -> KNeighborsClassifier:
    """
    Tối ưu hyperparameters cho KNN bằng GridSearchCV

    Args:
        X_train: Training features
        y_train: Training target

    Returns:
        Best KNN model
    """
    print("Tuning KNN hyperparameters...")

    # Định nghĩa parameter grid
    param_grid = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    # Khởi tạo model
    knn = KNeighborsClassifier()

    # Grid search
    grid_search = GridSearchCV(
        knn, param_grid, cv=5, scoring='f1', n_jobs=-1, verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_

def train_models(X_train, y_train, tune_hyperparams: bool = False) -> Dict[str, Any]:
    """
    Train tất cả các mô hình

    Args:
        X_train: Training features
        y_train: Training target
        tune_hyperparams: Có tune hyperparameters không

    Returns:
        Dictionary các mô hình đã train
    """
    print("Training models...")

    models = {}

    # Logistic Regression
    print("Training Logistic Regression...")
    lr_model = create_logistic_regression()
    lr_model.fit(X_train, y_train)
    models['Logistic Regression'] = lr_model

    # Decision Tree
    print("Training Decision Tree...")
    dt_model = create_decision_tree()
    dt_model.fit(X_train, y_train)
    models['Decision Tree'] = dt_model

    # KNN
    print("Training KNN...")
    if tune_hyperparams:
        knn_model = tune_knn_hyperparameters(X_train, y_train)
    else:
        knn_model = create_knn()
        knn_model.fit(X_train, y_train)
    models['K-Nearest Neighbors'] = knn_model

    # Random Forest
    print("Training Random Forest...")
    if tune_hyperparams:
        rf_model = tune_random_forest_hyperparameters(X_train, y_train)
    else:
        rf_model = create_random_forest()
        rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model

    # Voting Classifier (Bonus)
    print("Training Voting Classifier...")
    voting_model = create_voting_classifier({
        'lr': models['Logistic Regression'],
        'dt': models['Decision Tree'],
        'rf': models['Random Forest']
    })
    voting_model.fit(X_train, y_train)
    models['Voting Classifier'] = voting_model

    print(f"Successfully trained {len(models)} models.")
    return models

def save_best_model(model, model_name: str, save_path: str = 'models/best_model.pkl'):
    """
    Lưu mô hình tốt nhất

    Args:
        model: Mô hình cần lưu
        model_name: Tên mô hình
        save_path: Đường dẫn lưu
    """
    # Tạo thư mục nếu chưa có
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Lưu model
    joblib.dump(model, save_path)
    print(f"Best model ({model_name}) saved to {save_path}")