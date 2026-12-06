# Student Digital Life — Screen Time & Academic Performance

**Python · Exploratory Data Analysis · Pandas · Matplotlib · Seaborn · Plotly · Dash**

Exploratory analysis of a **synthetic dataset containing 15,000 student records and 18 columns**. This project investigates how study time, digital habits, sleep, and other lifestyle factors relate to final exam scores. It includes a Jupyter notebook and an interactive Plotly Dash dashboard.

> **Scope:** Exploratory data analysis, visualization, and demonstration machine-learning models. The mental-health-status classifier predicts labels in the supplied **synthetic** dataset; it is not a clinical screening or diagnostic tool. Correlations are descriptive and do not establish causal effects.

## Mental health label classifier

The notebook trains an Extra Trees classifier to predict the dataset's `mental_health_status` label (`Poor`, `Average`, or `Good`). On a stratified 20% holdout, it achieved **44.9% accuracy**, **44.7% balanced accuracy**, and **44.4% macro-F1**. The majority-class baseline had **45.3% accuracy** and **20.8% macro-F1**. This modest result is not reliable for decisions about individuals. `final_exam_score` is among the model inputs, so it is an end-of-period demonstration rather than a pre-exam forecast.

The notebook uses a stratified split and cross-validation to select the model, then saves it as `mental_health_classifier.joblib`. The FastAPI web app exposes this saved model at `/api/predict/mental-health` and includes the estimate in its predictor form. Its output should not be interpreted as a person's real mental-health status.

## At a glance

- **Dataset:** 15,000 rows × 18 columns; source: [Digital Distraction vs Academic Performance on Kaggle](https://www.kaggle.com/datasets/neurocipher/digital-distraction-vs-academic-performance), by neurocipher.
- **Analysis:** Data inspection, descriptive statistics, distributions, correlation analysis, and study/score profile comparisons.
- **Dashboard:** Five interactive filters covering gender, mental health, parent education, internet quality, and age.
- **Reported finding:** In the notebook, study hours have the strongest observed individual correlation with final exam score (approximately **r = 0.64**). This does not imply that changing study hours alone will cause the corresponding score change.

## Project structure

| File | Purpose |
| --- | --- |
| [`student_digital_life_analysis.ipynb`](student_digital_life_analysis.ipynb) | Exploratory analysis notebook and visualizations |
| [`mental_health_classifier.joblib`](mental_health_classifier.joblib) | Demonstration classifier for the synthetic mental health status labels |
| [`app.py`](app.py) and [`templates/index.html`](templates/index.html) | FastAPI service and web UI for score and synthetic mental-health-label estimates |
| [`dashboard.py`](dashboard.py) | Interactive Plotly Dash dashboard |
| [`student_digital_life.csv`](student_digital_life.csv) | Synthetic data supplied with the project |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [`scripts/check_dataset.py`](scripts/check_dataset.py) | Repeatable dataset integrity and correlation check |

## Get started

**Requirements:** Python 3.10+ and a terminal. Run all commands **from the repository root** (the folder containing `dashboard.py` and the CSV).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_dataset.py
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` instead.

### Open the notebook

```bash
jupyter notebook student_digital_life_analysis.ipynb
```

### Run the dashboard

```bash
python dashboard.py
```

Open **http://127.0.0.1:8050/**. Use the five filters to compare subgroups. The charts and summary values respond to the selected data.

`dashboard.py` reads `student_digital_life.csv` relative to your **current working directory**, so run it from the repository root. To use another CSV with the same schema, set the `CSV_PATH` environment variable:

```bash
CSV_PATH=/path/to/your.csv python dashboard.py
```

**No editing of a personal `/Users/.../Desktop` path is required.**

### Run the FastAPI predictor

```bash
python app.py
```

Open **http://127.0.0.1:8000/** for the web UI or **http://127.0.0.1:8000/docs** for the API docs. The mental-health-label estimate uses the supplied synthetic dataset model and is not a screening or diagnostic result.

## Analysis approach

1. Inspect the structure and completeness of the student dataset.
2. Explore exam score, screen-time, attendance, sleep, and study-time distributions.
3. Compare correlations and grouped profiles using descriptive statistics and visualizations.
4. Build an interactive dashboard for viewing patterns by student characteristics.
5. Explain limitations before interpreting associations.

The project uses pre-existing synthetic observations, so the plots provide **exploratory evidence**, not validated causal conclusions or real-world treatment recommendations. Dashboard filters may yield small subgroups; interpret those cautiously.

## Reproducibility check

Run:

```bash
python scripts/check_dataset.py
```

The check confirms that the dataset is readable, contains the required 18 fields and 15,000 records, has no missing or duplicate rows, and reports the observed study-time/exam-score Pearson correlation. It does not train a predictive model.

## Data source and attribution

The dataset is credited to **neurocipher**, [Digital Distraction vs Academic Performance (Kaggle)](https://www.kaggle.com/datasets/neurocipher/digital-distraction-vs-academic-performance). It is described as **synthetic** in the project's notebook. Consult the source listing for the dataset's licensing and usage conditions; the code repository does not grant additional rights to the original dataset.

## Project status

This is a portfolio project focused on **EDA, interpretation, interactive communication, and demonstration ML**. Model metrics are documented with a reproducible train/test split; the synthetic data and weak holdout performance limit real-world conclusions.
