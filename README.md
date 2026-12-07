# Pronóstico de combustibles (FastAPI + ARIMA/SARIMA/HMM)

## Pasos
1. `pip install -r requirements.txt`
2. `python train.py` (descarga el CSV con gdown) o `python train.py ruta/precios.csv`
   -> genera `predictor.joblib` (tarda unos minutos con tus datos reales).
3. `uvicorn main:app --reload` y abre http://127.0.0.1:8000

## Rutas
- `/` inicio con 3 botones · `/regular` `/premium` `/diesel` páginas con formulario
- `POST /api/{regular|premium|diesel}/pronostico`  body: `{"precio":23.9,"fecha":"2026-12-06","meses":3,"umbral":55}`
- `GET /salud`  Swagger en `/docs`

## Render
- Build: `pip install -r requirements.txt` · Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Sube `predictor.joblib` al repo (mismas versiones de statsmodels/pmdarima/hmmlearn que al entrenar).
