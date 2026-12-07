"""
Entrenamiento OFFLINE. Genera predictor.joblib que la API carga al arrancar.

Uso:
    python train.py                       # descarga el CSV con gdown (como en tu notebook)
    python train.py ruta/precios.csv      # usa un CSV local (columnas: fecha, gasolina_regular, gasolina_premium, diesel)
"""
import os
import sys

import joblib
import pandas as pd

from combustible import CombustiblePredictor

COLS = ["gasolina_regular", "gasolina_premium", "diesel"]
URL_CARPETA = "https://drive.google.com/drive/folders/17ofllpl7uoD0FbrV11IBxrmVRYLFtmAN"


def cargar_diario(ruta_csv=None):
    if ruta_csv is None:
        import gdown

        destino = "datos_gasolina"
        if not os.path.exists(destino):
            gdown.download_folder(URL_CARPETA, output=destino, quiet=True)
        for raiz, _, archivos in os.walk(destino):
            if "precios_diarios_nacional.csv" in archivos:
                ruta_csv = os.path.join(raiz, "precios_diarios_nacional.csv")
                break
        else:
            raise FileNotFoundError("precios_diarios_nacional.csv")
    return pd.read_csv(ruta_csv, parse_dates=["fecha"]).sort_values("fecha")


if __name__ == "__main__":
    diario = cargar_diario(sys.argv[1] if len(sys.argv) > 1 else None)
    mensual = diario.set_index("fecha")[COLS].resample("MS").mean().interpolate()

    predictor = CombustiblePredictor()
    predictor.entrenar_modelos_pronostico(mensual)
    predictor.entrenar_hmm(diario)

    joblib.dump(predictor, "predictor.joblib")
    print("Listo: predictor.joblib generado.")
