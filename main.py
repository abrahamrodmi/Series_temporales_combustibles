"""
Servicio web FastAPI: pronóstico de combustibles con ARIMA, SARIMA y HMM.

"""
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles

from combustible import CombustiblePredictor  # noqa: F401  (necesario para joblib.load)

BASE = Path(__file__).parent
MODELO = BASE / "predictor.joblib"
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
# slug de la URL -> (columna del modelo, nombre visible)
COMBUSTIBLES = {
    "regular": ("gasolina_regular", "Gasolina Regular"),
    "premium": ("gasolina_premium", "Gasolina Premium"),
    "diesel": ("diesel", "Diésel"),
}

estado = {}
templates = Jinja2Templates(directory=str(BASE / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Se carga una sola vez al arrancar: el entrenamiento se hace offline (train.py)
    if not MODELO.exists():
        raise RuntimeError("No existe predictor.joblib. Ejecuta primero: python train.py")
    estado["predictor"] = joblib.load(MODELO)
    yield
    estado.clear()


app = FastAPI(title="Pronóstico de combustibles", version="1.0", lifespan=lifespan)


class Consulta(BaseModel):
    precio: float = Field(gt=0, lt=200, description="Precio por litro en pesos")
    fecha: date = Field(description="Fecha del precio (YYYY-MM-DD)")
    meses: int = Field(3, ge=1, le=12, description="Meses a pronosticar")
    umbral: float = Field(55, ge=50, le=95, description="Umbral de decisión en %")


def _resolver(slug: str):
    if slug not in COMBUSTIBLES:
        raise HTTPException(status_code=404, detail=f"Combustible '{slug}' no existe. Usa: {list(COMBUSTIBLES)}")
    return COMBUSTIBLES[slug]


# ------------------------------- Páginas -------------------------------
@app.get("/", response_class=HTMLResponse)
def inicio(request: Request):
    return templates.TemplateResponse(request, "index.html", {"combustibles": COMBUSTIBLES})


@app.get("/salud")
def salud():
    p = estado["predictor"]
    return {"estado": "ok", "datos_hasta": p.serie_mensual.index[-1].strftime("%Y-%m")}


@app.get("/{slug}", response_class=HTMLResponse)
def pagina_combustible(request: Request, slug: str):
    columna, nombre = _resolver(slug)
    p = estado["predictor"]
    ctx = {
        "slug": slug,
        "nombre": nombre,
        "ultimo_precio": round(p.ultimo_precio[columna], 2),
        "ultima_fecha": p.ultima_fecha[columna].date().isoformat(),
        "hoy": date.today().isoformat(),
    }
    return templates.TemplateResponse(request, "combustible.html", ctx)


# --------------------------------- API ---------------------------------
@app.post("/api/{slug}/pronostico")
def pronostico(slug: str, q: Consulta):
    columna, _ = _resolver(slug)
    try:
        return estado["predictor"].analizar(
            combustible=columna,
            precio_actual=q.precio,
            fecha=q.fecha,
            meses=q.meses,
            umbral=q.umbral / 100,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
