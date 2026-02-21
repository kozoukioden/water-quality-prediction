
# Water Quality & Potability Prediction

## Project Overview
This project applies machine learning techniques to predict the potability of water based on its chemical properties. Using the **CRISP-DM** (Cross-Industry Standard Process for Data Mining) methodology, we analyze various water quality metrics to classify samples as safe (1) or unsafe (0) for human consumption.

## Dataset
The dataset used is the [Water Potability Dataset](https://www.kaggle.com/adityakadiwal/water-potability) from Kaggle.
It contains 3276 variable observations with the following features:
- **ph**: pH of water (0 to 14).
- **Hardness**: Capacity of water to precipitate soap in mg/L.
- **Solids**: Total dissolved solids in ppm.
- **Chloramines**: Amount of Chloramines in ppm.
- **Sulfate**: Amount of Sulfates dissolved in mg/L.
- **Conductivity**: Electrical conductivity of water in μS/cm.
- **Organic_carbon**: Amount of organic carbon in ppm.
- **Trihalomethanes**: Amount of Trihalomethanes in μg/L.
- **Turbidity**: Measure of light emiting property of water in NTU.
- **Potability**: Indicates if water is safe for human consumption (Target Variable).

## Methodology
1.  **Data Understanding**: Exploratory Data Analysis (EDA) to understand distributions and correlations.
2.  **Data Preparation**: 
    - Handling missing values (Imputation).
    - Data Scaling (StandardScaler).
    - Outlier analysis.
3.  **Modeling**:
    - Logistic Regression
    - Decision Tree Classifier
    - Random Forest Classifier
4.  **Evaluation**:
    - Accuracy, Precision, Recall, F1-Score.
    - Confusion Matrix and ROC Curve analysis.

## Results
The **Random Forest Classifier** achieved the best performance with an accuracy of approximately **68%**.

All detailed outputs (visualizations and metrics) can be found in the `outputs/` directory.

## Installation & Usage

1.  Clone the repository:
    ```bash
    git clone https://github.com/kozoukioden/water-quality-prediction.git
    cd water-quality-prediction
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Run the analysis script:
    ```bash
    python water_quality_prediction.py
    ```

## Author
**Kozoukioden**  
*Data Science & Machine Learning Enthusiast*
