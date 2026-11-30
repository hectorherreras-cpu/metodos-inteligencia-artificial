"""Predicción batch de riesgo de diabetes.

Uso:
    python predict.py --input data_inference.csv --model artefacto_modelo --output predictions.csv
"""
import argparse, hashlib, json, os, sys, time
from datetime import datetime, timezone

import joblib
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cargar_modelo(ruta):
    """Carga pesos, escalador y metadatos del paquete del modelo."""
    sys.path.insert(0, ruta)                       # model.py viaja dentro del paquete
    from model import MLP
    meta = json.load(open(os.path.join(ruta, "metadata.json"), encoding="utf-8"))
    for archivo in ["modelo.pt", "preprocesador.joblib"]:
        if sha256(os.path.join(ruta, archivo)) != meta["hash_sha256"][archivo]:
            raise RuntimeError(f"{archivo} no coincide con metadata.json: el modelo fue modificado")
    prep = joblib.load(os.path.join(ruta, "preprocesador.joblib"))
    red = MLP(**meta["arquitectura"])
    red.load_state_dict(torch.load(os.path.join(ruta, "modelo.pt")))
    red.eval()
    return red, prep, meta


def main():
    ap = argparse.ArgumentParser(description="Predicción de probabilidad de diabetes")
    ap.add_argument("--input", default="data_inference.csv")
    ap.add_argument("--model", default="artefacto_modelo")
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--log", default="logs/metricas_prediccion.csv")
    args = ap.parse_args()
    t0 = time.perf_counter()

    red, prep, meta = cargar_modelo(args.model)
    print(f"Modelo cargado: {meta['nombre_modelo']} v{meta['version']} (umbral {meta['umbral_decision']})")

    df = pd.read_csv(args.input)
    faltan = [c for c in [meta["id_col"]] + meta["features"] if c not in df.columns]
    if faltan:
        sys.exit(f"ERROR: faltan columnas en {args.input}: {faltan}")
    X = df[meta["features"]].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        sys.exit(f"ERROR: hay {int(X.isna().any(axis=1).sum())} filas con valores nulos o no numéricos")
    fuera = sum(((X[c] < r["min"]) | (X[c] > r["max"])) for c, r in meta["rangos_entrenamiento"].items()) > 0
    if fuera.any():
        print(f"AVISO: {int(fuera.sum())} filas tienen alguna variable fuera del rango de entrenamiento "
              f"(IDs: {', '.join(df.loc[fuera, meta['id_col']].astype(str))})")

    x = torch.tensor(prep["scaler"].transform(X), dtype=torch.float32)
    proba = red.predict_proba(x).numpy()
    pred = (proba >= meta["umbral_decision"]).astype(int)

    salida = pd.DataFrame({"ID": df[meta["id_col"]], "probabilidad": proba.round(4), "prediccion": pred})
    salida.to_csv(args.output, index=False)
    print(f"Guardado {args.output}: {len(salida)} pacientes, {pred.sum()} marcados como riesgo de diabetes")

    registro = {"fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "archivo": os.path.basename(args.input), "version_modelo": meta["version"],
                "filas": len(df), "fuera_de_rango": int(fuera.sum()), "pct_positivos": round(float(pred.mean()), 4),
                "prob_media": round(float(proba.mean()), 4)}
    if meta["target"] in df.columns:               # si llega la etiqueta real, se mide el desempeño
        yv = df[meta["target"]].astype(int)
        registro.update({"auc": round(roc_auc_score(yv, proba), 4), "accuracy": round(accuracy_score(yv, pred), 4),
                         "recall": round(recall_score(yv, pred), 4), "precision": round(precision_score(yv, pred), 4)})
        print(f"Etiquetas disponibles -> AUC {registro['auc']} | accuracy {registro['accuracy']} | "
              f"recall {registro['recall']} | precision {registro['precision']}")
    registro["segundos"] = round(time.perf_counter() - t0, 3)
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    nuevo = pd.DataFrame([registro])
    if os.path.exists(args.log):                   # agrega la ejecución al historial (alinea columnas)
        nuevo = pd.concat([pd.read_csv(args.log), nuevo], ignore_index=True)
    nuevo.to_csv(args.log, index=False)
    print(f"Métricas registradas en {args.log}")


if __name__ == "__main__":
    main()
