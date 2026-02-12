🩺 Explainable AI for Cardiovascular Health
A SHAP-based Framework for Interpretable Heart Disease Prediction

📌 Project Overview
Heart disease is the leading cause of mortality worldwide. This project proposes an enhanced heart disease risk prediction system using Extreme Gradient Boosting (XGBoost) and Explainable AI (XAI).
Unlike traditional "black-box" models, this framework provides interpretable, visual evidence for every prediction to assist clinicians in making informed medical decisions.

 🚀 Key Highlights
* High Accuracy: Developed a model using XGBoost that achieves a predictive accuracy of 85% to 87%.
* Interpretability: Integrated the SHAP (Shapley Additive Explanations) algorithm to visualize feature contributions via waterfall techniques.
* Real-world Deployment: Built an interactive Streamlit application using joblib for practical risk assessment.
* Comprehensive EDA: Utilized 3D scatter graphs, violin plots, and interactive Plotly visualizations to analyze clinical features.

 🛠️ Technical Workflow
* Data Preprocessing & EDA: Cleaned clinical data and used depth statistics to identify influential observations and outliers.
* Feature Engineering: Enhanced the predictability of the dataset by focusing on key clinical markers like cholesterol, age, and blood pressure.
* Model Selection: Compared Random Forest and XGBoost; XGBoost was selected for its superior performance in capturing complex patterns.
* XAI Integration: Applied SHAP values to decompose the contribution of individual features (e.g., chest pain type, max heart rate) to the final risk score.

 📂 Repository Structure
* app.py: Streamlit interactive application.
* model/: Saved XGBoost and Random Forest models using joblib.
* notebooks/: Exploratory Data Analysis and SHAP value generation.
* data/: Heart disease dataset (Kaggle).
