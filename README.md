# RoadSense

Machine-learning road surface classification from smartphone inertial sensors:
**Normal Road / Bump (Speed Breaker) / Pothole**.

Based on the RoadSense academic report (MCA, Unit-2 Supervised ML), which
benchmarked 8 algorithms on the RoadSens-4M research dataset
(239,438 records, 100 Hz accelerometer + gyroscope). Random Forest performed
best: **74.0% accuracy, 73.48% macro-F1**.

## Screenshot

![RoadSense](docs/home.png)

## Live demo

- Frontend: https://rahulkumar-devhub.github.io/roadsense/
- Backend API: https://roadsense-api-gp73.onrender.com/api/health

> Honest note: the live API runs a **demonstration model** trained on
> synthetic windows shaped like the real sensor signals. It is not trained
> on RoadSens-4M in this deployment; the report's metrics are from the
> real dataset.

## Structure

- `frontend/index.html` — interactive 3D electric-SUV simulation (Three.js, drag to rotate), live sensor oscilloscope,
  prediction card, CSV analyzer (GitHub Pages)
- `backend/app.py` — Flask + scikit-learn Random Forest API (Render)
  - `GET /api/health`
  - `POST /api/predict` — `{samples:[{acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z}, …]}`
    or `{scenario:"normal|bump|pothole"}`
  - `POST /api/analyze-csv` — multipart CSV, 1 s windows, 50% overlap
  - `GET /api/sample-csv`

## Run locally

```bash
cd backend && pip install -r requirements.txt && python app.py
# open frontend/index.html
```
