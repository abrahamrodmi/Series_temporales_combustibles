"""
Modelo unificado (ARIMA + SARIMA + HMM) y lógica de análisis para el servicio web.

IMPORTANTE: esta clase debe vivir en este archivo (no en el notebook) para que
joblib pueda deserializarla desde la API.
"""
import logging

import numpy as np
import pandas as pd
from hmmlearn import hmm
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX

ETIQUETAS_ESTADO = {"baja": "Bajista", "lateral": "Lateral", "alza": "Alcista"}


class CombustiblePredictor:
    def __init__(self):
        self.cols = ["gasolina_regular", "gasolina_premium", "diesel"]
        self.modelos_arima = {}
        self.modelos_sarima = {}
        self.modelos_hmm = {}
        self.hmm_idx = {}          # {col: {"baja": i, "lateral": j, "alza": k}}
        self.ultimo_precio = {}    # último precio diario conocido
        self.ultima_fecha = {}     # fecha de ese precio
        self.serie_mensual = None  # promedios mensuales (índice MS)

    # ------------------------------------------------------------------
    # ENTRENAMIENTO (se ejecuta offline con train.py)
    # ------------------------------------------------------------------
    def entrenar_modelos_pronostico(self, df_mensual):
        from pmdarima import auto_arima  # solo hace falta al entrenar

        self.serie_mensual = df_mensual.copy()
        for c in self.cols:
            print(f"Entrenando ARIMA para {c}...")
            a = auto_arima(df_mensual[c], seasonal=False, stepwise=True, suppress_warnings=True)
            self.modelos_arima[c] = SARIMAX(df_mensual[c], order=a.order).fit(disp=False)

            print(f"Entrenando SARIMA para {c}...")
            s = auto_arima(df_mensual[c], seasonal=True, m=12, stepwise=True, suppress_warnings=True)
            self.modelos_sarima[c] = SARIMAX(
                df_mensual[c],
                order=s.order,
                seasonal_order=s.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)

    def entrenar_hmm(self, df_diario):
        """df_diario debe tener la columna 'fecha' y una columna por combustible."""
        for c in self.cols:
            print(f"Entrenando HMM para {c}...")
            serie = df_diario.dropna(subset=[c])
            cambios = serie[c].diff().dropna().to_frame("cambio")
            X = cambios[["cambio"]].values

            # Varias inicializaciones y nos quedamos con la de mayor log-verosimilitud.
            # min_covar evita varianzas ~0 (cambios diarios de centavos) que causan
            # el aviso "Model is not converging" de hmmlearn.
            logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
            model, mejor = None, -np.inf
            for semilla in range(10):
                cand = hmm.GaussianHMM(
                    n_components=3, covariance_type="full", n_iter=500,
                    tol=1e-3, min_covar=1e-5, random_state=semilla,
                )
                try:
                    cand.fit(X)
                    score = cand.score(X)
                except Exception:
                    continue
                if np.isfinite(score) and score > mejor:
                    model, mejor = cand, score
            if model is None:
                raise RuntimeError(f"El HMM no pudo entrenarse para {c}")
            print(f"  mejor log-verosimilitud HMM ({c}): {mejor:.2f}")
            self.modelos_hmm[c] = model

            orden = np.argsort(model.means_[:, 0])  # menor media = bajista
            self.hmm_idx[c] = {"baja": int(orden[0]), "lateral": int(orden[1]), "alza": int(orden[2])}
            self.ultimo_precio[c] = float(serie[c].iloc[-1])
            self.ultima_fecha[c] = pd.Timestamp(serie["fecha"].iloc[-1])

    # ------------------------------------------------------------------
    # UTILIDADES INTERNAS
    # ------------------------------------------------------------------
    @staticmethod
    def _meses_entre(a, b):
        return (b.year - a.year) * 12 + (b.month - a.month)

    @staticmethod
    def _extender(resultado, ultimo_mes, gap, precio, nombre):
        """
        Añade el precio observado al modelo SIN reentrenar (refit=False).
        Si la fecha cae varios meses después del último dato, los meses
        intermedios se rellenan con el propio pronóstico del modelo.
        """
        idx = pd.date_range(ultimo_mes + pd.offsets.MonthBegin(1), periods=gap, freq="MS")
        valores = []
        if gap > 1:
            relleno = np.asarray(resultado.get_forecast(steps=gap - 1).predicted_mean)
            valores.extend(relleno.tolist())
        valores.append(precio)
        # el nombre debe coincidir con el de la serie original del modelo
        return resultado.append(pd.Series(valores, index=idx, name=nombre), refit=False)

    def _posterior_hmm(self, combustible, cambio_diario):
        """
        Probabilidad de cada estado dado el cambio observado y, propagada un paso,
        la del siguiente estado. Se usa la distribución estacionaria como prior
        (predict() con una sola observación quedaría sesgado por startprob_).
        """
        m = self.modelos_hmm[combustible]
        T = m.transmat_
        vals, vecs = np.linalg.eig(T.T)
        pi = np.abs(np.real(vecs[:, np.argmin(np.abs(vals - 1))]))
        pi = pi / pi.sum()

        medias = m.means_[:, 0]
        desv = np.sqrt(np.array([np.ravel(c)[0] for c in m.covars_]))
        lik = norm.pdf(cambio_diario, medias, np.maximum(desv, 1e-9))

        post = pi * lik
        s = post.sum()
        post = post / s if s > 0 else pi
        return post, post @ T

    # ------------------------------------------------------------------
    # ANÁLISIS PARA EL USUARIO
    # ------------------------------------------------------------------
    def analizar(self, combustible, precio_actual, fecha, meses=3, umbral=0.55, peso_modelos=0.6):
        if combustible not in self.cols:
            raise ValueError(f"Combustible no soportado. Elija entre: {self.cols}")

        fecha = pd.Timestamp(fecha)
        mes_obs = fecha.to_period("M").to_timestamp()
        serie = self.serie_mensual[combustible]
        ultimo_mes = serie.index[-1]
        gap = self._meses_entre(ultimo_mes, mes_obs)
        obs_label = mes_obs.strftime("%Y-%m")

        advertencia = None
        if gap < 1:
            advertencia = (
                f"La fecha ingresada está dentro del rango histórico (datos hasta "
                f"{ultimo_mes.strftime('%Y-%m')}). El pronóstico parte del último dato disponible."
            )

        # ---------- ARIMA / SARIMA ----------
        modelos, probs_baja = {}, []
        for nombre, almacen in (("arima", self.modelos_arima), ("sarima", self.modelos_sarima)):
            base = almacen[combustible]
            res = self._extender(base, ultimo_mes, gap, precio_actual, combustible) if gap >= 1 else base
            fc = res.get_forecast(steps=meses)
            media = np.asarray(fc.predicted_mean, dtype=float)
            se = np.asarray(fc.se_mean, dtype=float)
            ic = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
            # P(precio futuro < precio actual) bajo aproximación normal
            p_baja = norm.cdf((precio_actual - media) / np.maximum(se, 1e-9))
            probs_baja.extend(p_baja.tolist())
            modelos[nombre] = {
                "indice": list(fc.predicted_mean.index),
                "fechas": [d.strftime("%Y-%m") for d in fc.predicted_mean.index],
                "prediccion": media,
                "ic_inf": ic[:, 0],
                "ic_sup": ic[:, 1],
                "prob_baja": float(p_baja.mean()),
            }

        p_mod_baja = float(np.mean(probs_baja))

        # ---------- HMM ----------
        dias = max((fecha - self.ultima_fecha[combustible]).days, 1)
        cambio_diario = (precio_actual - self.ultimo_precio[combustible]) / dias
        post, p_sig = self._posterior_hmm(combustible, cambio_diario)
        idx = self.hmm_idx[combustible]
        estado_actual = max(idx, key=lambda k: post[idx[k]])
        h_baja, h_lat, h_alza = (float(p_sig[idx[k]]) for k in ("baja", "lateral", "alza"))

        # ---------- Combinación ----------
        w = peso_modelos
        p_baja = w * p_mod_baja + (1 - w) * h_baja
        p_alza = w * (1 - p_mod_baja) + (1 - w) * h_alza
        p_lat = (1 - w) * h_lat

        if p_baja >= umbral:
            codigo, color, hexa = "baja", "verde", "#16a34a"
            titulo = "Tendencia a la baja"
            detalle = "Se espera que el precio baje. Puedes esperar antes de cargar."
        elif p_alza >= umbral:
            codigo, color, hexa = "alza", "rojo", "#dc2626"
            titulo = "Tendencia alcista"
            detalle = "Se espera que el precio suba. Conviene cargar pronto."
        else:
            codigo, color, hexa = "neutral", "ambar", "#d97706"
            titulo = "Sin tendencia clara"
            detalle = "Ninguna tendencia supera el umbral. Decide según tu necesidad."

        a, s = modelos["arima"], modelos["sarima"]
        texto = (
            f"Con un precio de ${precio_actual:.2f} registrado en {fecha.strftime('%d/%m/%Y')}, "
            f"la probabilidad de tendencia a la baja es {p_baja*100:.0f}%, "
            f"de tendencia alcista {p_alza*100:.0f}% y de comportamiento lateral {p_lat*100:.0f}%. "
            f"El HMM clasifica el mercado como {ETIQUETAS_ESTADO[estado_actual].lower()} "
            f"(cambio de {cambio_diario:+.3f} $/día respecto al último dato). "
            f"ARIMA proyecta ${a['prediccion'][-1]:.2f} y SARIMA ${s['prediccion'][-1]:.2f} "
            f"para {a['fechas'][-1]}. Es una tendencia estadística, no una garantía."
        )

        # ---------- Datos para la gráfica ----------
        hist = serie.tail(24)
        fin = max(m["indice"][-1] for m in modelos.values())
        eje = [d.strftime("%Y-%m") for d in pd.date_range(hist.index[0], max(fin, mes_obs), freq="MS")]

        def alinear(fechas, valores):
            d = dict(zip(fechas, valores))
            return [None if d.get(e) is None else round(float(d[e]), 4) for e in eje]

        def con_ancla(fechas, valores):
            # conecta la línea de pronóstico con el precio ingresado
            if gap >= 1:
                return [obs_label] + fechas, [precio_actual] + list(valores)
            return fechas, list(valores)

        f_a, v_a = con_ancla(a["fechas"], a["prediccion"])
        f_s, v_s = con_ancla(s["fechas"], s["prediccion"])
        f_i, v_i = con_ancla(s["fechas"], s["ic_inf"])
        f_u, v_u = con_ancla(s["fechas"], s["ic_sup"])

        grafica = {
            "etiquetas": eje,
            "historico": alinear([d.strftime("%Y-%m") for d in hist.index], hist.values),
            "precio_ingresado": alinear([obs_label], [precio_actual]),
            "arima": alinear(f_a, v_a),
            "sarima": alinear(f_s, v_s),
            "sarima_inf": alinear(f_i, v_i),
            "sarima_sup": alinear(f_u, v_u),
        }

        def publicar(m):
            return {
                "fechas": m["fechas"],
                "prediccion": [round(float(x), 4) for x in m["prediccion"]],
                "intervalo_confianza_95": [
                    [round(float(lo), 4), round(float(hi), 4)] for lo, hi in zip(m["ic_inf"], m["ic_sup"])
                ],
                "prob_baja_pct": round(m["prob_baja"] * 100, 1),
            }

        return {
            "combustible": combustible,
            "fecha": fecha.date().isoformat(),
            "precio_actual": precio_actual,
            "meses": meses,
            "advertencia": advertencia,
            "probabilidades": {
                "baja": round(p_baja * 100, 1),
                "lateral": round(p_lat * 100, 1),
                "alza": round(p_alza * 100, 1),
            },
            "veredicto": {
                "codigo": codigo,
                "color": color,
                "hex": hexa,
                "titulo": titulo,
                "detalle": detalle,
                "umbral_pct": round(umbral * 100, 1),
            },
            "texto": texto,
            "modelos": {"arima": publicar(a), "sarima": publicar(s)},
            "hmm": {
                "cambio_diario": round(float(cambio_diario), 4),
                "estado_actual": ETIQUETAS_ESTADO[estado_actual],
                "prob_siguiente_estado_pct": {
                    "Bajista": round(h_baja * 100, 1),
                    "Lateral": round(h_lat * 100, 1),
                    "Alcista": round(h_alza * 100, 1),
                },
            },
            "grafica": grafica,
        }
