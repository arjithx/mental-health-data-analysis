# mental-health-data-analysis
#  Mental Health Prediction & Analysis using Survey Data

##  Overview

This project analyzes mental health trends in the workplace using survey data from the tech industry. It combines **Exploratory Data Analysis (EDA)** with **Machine Learning (Logistic Regression)** to understand patterns and predict whether an individual is likely to seek mental health treatment.

The project focuses on identifying key factors such as work stress, age, gender, and workplace support that influence mental health.

---

##  Objectives

* Analyze mental health trends across demographics
* Study the impact of workplace factors on mental health
* Identify patterns in treatment-seeking behavior
* Build a predictive model using Logistic Regression
* Generate actionable insights from data

---

##  Dataset

* **Source:** Kaggle – Mental Health in Tech Survey
* **File Used:** `survey.csv`
* **Records:** ~1200+ responses
* **Target Variable:** `treatment` (Yes / No)

---

##  Tech Stack

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn

---

##  Data Preprocessing

* Removed irrelevant columns (`Timestamp`, `Country`, etc.)
* Filtered invalid age values (below 18 and above 75)
* Cleaned inconsistent gender entries
* Filled missing categorical values using mode
* Encoded categorical variables for machine learning

---

##  Exploratory Data Analysis

###  Key Analyses

* Treatment distribution across dataset
* Gender vs mental health treatment
* Age distribution (overall and by treatment)
* Work interference vs mental health
* Workplace support factors vs treatment

---

##  Visualizations Generated

The project generates and saves the following figures:

* `fig1_treatment_overview.png`
* `fig2_age_analysis.png`
* `fig3_work_interference.png`
* `fig4_support_factors.png`
* `fig5_correlation_heatmap.png`
* `fig6_model_evaluation.png`

All visualizations are automatically saved during execution.

---

##  Machine Learning Model

* **Algorithm:** Logistic Regression
* **Approach:** Binary Classification
* **Train/Test Split:** 80/20

---

##  Model Evaluation

* Accuracy Score
* Classification Report
* Confusion Matrix
* Feature Importance (based on coefficients)

---

##  Key Insights

* A significant percentage of employees seek mental health treatment
* Female employees are more likely to seek treatment than male employees
* Work interference strongly impacts mental health
* Younger individuals show higher willingness to seek help
* Workplace benefits and wellness programs improve treatment rates

---

##  Conclusion

The project highlights how workplace conditions and demographic factors influence mental health. By combining EDA and machine learning, it provides meaningful insights and a predictive model that can support early mental health intervention strategies.

---

##  Future Scope

* Apply advanced models (Random Forest, XGBoost)
* Build a web-based mental health prediction system
* Integrate real-time survey data
* Expand to multiple industries

---

##  Project Structure

```
mental-health-analysis-ml/
│── survey.csv
│── mental_health_analysis.py
│── fig1_treatment_overview.png
│── fig2_age_analysis.png
│── fig3_work_interference.png
│── fig4_support_factors.png
│── fig5_correlation_heatmap.png
│── fig6_model_evaluation.png
│── README.md
```

---

##  How to Run

1. Download dataset from Kaggle
2. Place `survey.csv` in the project folder
3. Run the script:

```
python mental_health_analysis.py
```

4. All graphs and results will be generated automatically

---

##  References

* https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey
* Scikit-learn Documentation
* Pandas & Seaborn Docs

---

##  Author

**Arjith V**
AI & Data Science Student

---

## ⭐ Notes

This project demonstrates real-world application of data science in mental health analysis and workplace well-being.

Based on full implementation and analysis script: 
