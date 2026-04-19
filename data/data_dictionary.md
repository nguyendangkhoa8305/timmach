# Data Dictionary for Heart Disease Dataset

This dataset contains clinical data for predicting heart disease. The target variable is `target` where:
- 0 = No heart disease
- 1 = Heart disease present

## Features Description

| Feature | Description | Type | Values |
|---------|-------------|------|--------|
| age | Age of the patient in years | Numeric | Continuous |
| sex | Gender of the patient | Categorical | 0 = Female, 1 = Male |
| cp | Chest pain type | Categorical | 0 = Typical angina, 1 = Atypical angina, 2 = Non-anginal pain, 3 = Asymptomatic |
| trestbps | Resting blood pressure (mm Hg) | Numeric | Continuous |
| chol | Serum cholesterol (mg/dl) | Numeric | Continuous |
| fbs | Fasting blood sugar > 120 mg/dl | Categorical | 0 = False, 1 = True |
| restecg | Resting electrocardiographic results | Categorical | 0 = Normal, 1 = ST-T wave abnormality, 2 = Left ventricular hypertrophy |
| thalach | Maximum heart rate achieved | Numeric | Continuous |
| exang | Exercise induced angina | Categorical | 0 = No, 1 = Yes |
| oldpeak | ST depression induced by exercise relative to rest | Numeric | Continuous |
| slope | Slope of the peak exercise ST segment | Categorical | 0 = Upsloping, 1 = Flat, 2 = Downsloping |
| ca | Number of major vessels colored by fluoroscopy | Numeric | 0-3 |
| thal | Thalassemia | Categorical | 1 = Normal, 2 = Fixed defect, 3 = Reversible defect |
| target | Presence of heart disease | Categorical | 0 = No disease, 1 = Disease |

## Notes
- All categorical variables are encoded as integers
- Missing values may be present and need to be handled
- This dataset is commonly used for binary classification tasks in machine learning