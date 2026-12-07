# Pronóstico de combustibles (FastAPI + ARIMA/SARIMA/HMM)

## Rutas
- `/` inicio con 3 botones · `/regular` `/premium` `/diesel` páginas con formulario
- `POST /api/{regular|premium|diesel}/pronostico`  body: `{"precio":23.9,"fecha":"2026-12-06","meses":3,"umbral":55}`
- `GET /salud`  Swagger en `/docs`


