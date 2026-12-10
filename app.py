from functools import lru_cache
from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'student_digital_life.csv'
MODEL_PATH = BASE_DIR / 'best_nn_model.joblib'
RISK_MODEL_PATH = BASE_DIR / 'best_risk_classifier.joblib'
MENTAL_HEALTH_MODEL_PATH = BASE_DIR / 'mental_health_classifier.joblib'
TEMPLATE_PATH = BASE_DIR / 'templates' / 'index.html'

app = FastAPI(title='Student Digital Life — EDA & AI Predictor', version='1.1.0')

# Load dataset (deduplicated) and trained models once at startup
df_eda = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
model = joblib.load(MODEL_PATH)
risk_model = joblib.load(RISK_MODEL_PATH)
RISK_LABELS = ['At-Risk (<60)', 'On-Track (60–84)', 'High Achiever (85+)']


class StudentInput(BaseModel):
    age: int = Field(21, ge=15, le=35)
    gender: str = 'Female'
    study_hours_per_day: float = Field(4.5, ge=0.0, le=16.0)
    smartphone_usage_hours: float = Field(5.0, ge=0.0, le=18.0)
    social_media_hours: float = Field(3.0, ge=0.0, le=16.0)
    gaming_hours: float = Field(2.0, ge=0.0, le=16.0)
    streaming_hours: float = Field(1.5, ge=0.0, le=16.0)
    sleep_hours: float = Field(7.0, ge=2.0, le=12.0)
    exercise_hours: float = Field(1.0, ge=0.0, le=8.0)
    class_attendance_percent: float = Field(85.0, ge=0.0, le=100.0)
    assignment_completion_percent: float = Field(80.0, ge=0.0, le=100.0)
    caffeine_intake_cups: int = Field(1, ge=0, le=12)
    mental_health_status: str = 'Average'
    parent_education_level: str = 'Bachelors'
    internet_quality: str = 'Good'
    motivation_level: float = Field(6.0, ge=1.0, le=10.0)


class MentalHealthInput(BaseModel):
    age: int = Field(21, ge=17, le=25)
    gender: Literal['Female', 'Male'] = 'Female'
    study_hours_per_day: float = Field(4.5, ge=0.0, le=12.0)
    smartphone_usage_hours: float = Field(5.0, ge=0.0, le=14.0)
    social_media_hours: float = Field(3.0, ge=0.0, le=9.0)
    gaming_hours: float = Field(2.0, ge=0.0, le=8.0)
    streaming_hours: float = Field(1.5, ge=0.0, le=6.0)
    sleep_hours: float = Field(7.0, ge=3.5, le=10.0)
    exercise_hours: float = Field(1.0, ge=0.0, le=4.7)
    class_attendance_percent: float = Field(85.0, ge=44.0, le=100.0)
    assignment_completion_percent: float = Field(80.0, ge=30.0, le=100.0)
    caffeine_intake_cups: int = Field(1, ge=0, le=8)
    parent_education_level: Literal['HighSchool', 'Bachelors', 'Masters', 'PhD'] = 'Bachelors'
    internet_quality: Literal['Good', 'Average', 'Poor'] = 'Good'
    motivation_level: float = Field(6.0, ge=1.0, le=10.0)
    final_exam_score: float = Field(75.0, ge=0.0, le=100.0)


@lru_cache(maxsize=1)
def get_mental_health_model() -> Pipeline:
    return joblib.load(MENTAL_HEALTH_MODEL_PATH)


def classify_grade(score: float) -> str:
    if score >= 85:
        return 'A (85–100)'
    if score >= 70:
        return 'B (70–84)'
    if score >= 50:
        return 'C (50–69)'
    return 'Fail (<50)'


@app.get('/', response_class=HTMLResponse)
def serve_home():
    return TEMPLATE_PATH.read_text(encoding='utf-8')


@app.get('/api/eda')
def get_eda_data(
    gender: str = Query('All'),
    mental_health_status: str = Query('All'),
    parent_education_level: str = Query('All'),
    internet_quality: str = Query('All'),
):
    filtered = df_eda.copy()
    if gender != 'All':
        filtered = filtered[filtered['gender'] == gender]
    if mental_health_status != 'All':
        filtered = filtered[filtered['mental_health_status'] == mental_health_status]
    if parent_education_level != 'All':
        filtered = filtered[filtered['parent_education_level'] == parent_education_level]
    if internet_quality != 'All':
        filtered = filtered[filtered['internet_quality'] == internet_quality]

    clean_scores = filtered['final_exam_score'].dropna()
    study_corr = filtered['study_hours_per_day'].corr(filtered['final_exam_score'])
    ceiling_pct = float((clean_scores == 100).mean() * 100) if len(clean_scores) else 0.0

    # Sample up to 600 points for smooth scatter rendering
    scatter_df = filtered[['study_hours_per_day', 'final_exam_score', 'mental_health_status']].dropna()
    if len(scatter_df) > 600:
        scatter_df = scatter_df.sample(600, random_state=42)

    screen_cols = ['smartphone_usage_hours', 'social_media_hours', 'gaming_hours', 'streaming_hours']
    screen_means = filtered[screen_cols].mean().round(2).to_dict()

    mh_means = (
        filtered.groupby('mental_health_status')['final_exam_score']
        .mean()
        .reindex(['Poor', 'Average', 'Good'])
        .round(2)
        .dropna()
        .to_dict()
    )

    mh_counts = (
        filtered['mental_health_status']
        .value_counts()
        .reindex(['Good', 'Average', 'Poor'])
        .dropna()
        .astype(int)
        .to_dict()
    )

    edu_order = ['HighSchool', 'Bachelors', 'Masters', 'PhD']
    grouped_edu = (
        filtered.groupby(['parent_education_level', 'gender'])['final_exam_score']
        .mean()
        .unstack()
        .reindex(edu_order)
        .round(2)
        .fillna(0)
    )
    grouped_edu_data = {
        'levels': [lvl for lvl in edu_order if lvl in grouped_edu.index],
        'Female': grouped_edu['Female'].tolist() if 'Female' in grouped_edu.columns else [],
        'Male': grouped_edu['Male'].tolist() if 'Male' in grouped_edu.columns else [],
    }

    return {
        'kpis': {
            'count': int(len(filtered)),
            'mean_score': round(float(clean_scores.mean()), 2) if len(clean_scores) else 0.0,
            'median_score': round(float(clean_scores.median()), 2) if len(clean_scores) else 0.0,
            'study_corr': round(float(study_corr), 3) if pd.notna(study_corr) else 0.0,
            'ceiling_pct': round(ceiling_pct, 1),
        },
        'scores': clean_scores.round(2).tolist(),
        'scatter': {
            'x': scatter_df['study_hours_per_day'].round(2).tolist(),
            'y': scatter_df['final_exam_score'].round(2).tolist(),
            'status': scatter_df['mental_health_status'].tolist(),
        },
        'screen_means': screen_means,
        'mh_means': mh_means,
        'mh_counts': mh_counts,
        'grouped_edu': grouped_edu_data,
    }


@app.post('/api/predict')
def predict_score(student: StudentInput):
    row = pd.DataFrame([student.model_dump()])
    pred = float(np.clip(model.predict(row)[0], 0.0, 100.0))
    grade = classify_grade(pred)
    risk = 'Pass (>= 50)' if pred >= 50.0 else 'At-Risk (< 50)'

    probs = risk_model.predict_proba(row)[0]
    tier_idx = int(np.argmax(probs))
    risk_tier = RISK_LABELS[tier_idx]
    risk_confidence = round(float(probs[tier_idx]) * 100, 1)

    total_screen = (
        student.smartphone_usage_hours
        + student.social_media_hours
        + student.gaming_hours
        + student.streaming_hours
    )
    tips = []
    if student.study_hours_per_day < 4.0:
        tips.append('Increase daily study time toward 4.5–6 hours (strongest driver, r = 0.64).')
    if student.smartphone_usage_hours > 6.5 or total_screen > 10.0:
        tips.append(f'Total screen time is {total_screen:.1f}h/day — cut non-study screen time below 10h to reduce distraction.')
    if student.sleep_hours < 6.5:
        tips.append('Aim for 7+ hours of sleep for better focus and retention.')
    if student.assignment_completion_percent < 75:
        tips.append('Boost assignment completion above 80% to raise your expected score.')
    if not tips:
        tips.append('Great balance! Maintain your current study, sleep, and screen-time habits.')

    return {
        'predicted_score': round(pred, 2),
        'grade_band': grade,
        'risk_status': risk,
        'risk_tier': risk_tier,
        'risk_confidence': risk_confidence,
        'tips': tips,
    }


@app.post('/api/predict/mental-health')
def predict_mental_health(student: MentalHealthInput):
    row = pd.DataFrame([student.model_dump()])
    predicted_status = str(get_mental_health_model().predict(row)[0])
    return {
        'predicted_status': predicted_status,
        'notice': (
            'This is a prediction of a synthetic dataset label, not a mental-health '
            'screening or diagnosis. The model performed near chance on held-out data.'
        ),
    }


if __name__ == '__main__':
    uvicorn.run('app:app', host='127.0.0.1', port=8000, reload=False)
