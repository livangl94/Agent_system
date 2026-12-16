import os
import glob
import json
import pandas as pd
import numpy as np

ARCHIVO_MEMORIA = "reglas_negocio.json"
CARPETA_DATOS = "datasets"

def gestionar_memoria(accion: str, nueva_regla: str = "") -> str:
    """Lee o actualiza la memoria persistente del agente."""
    if not os.path.exists(ARCHIVO_MEMORIA):
        with open(ARCHIVO_MEMORIA, "w") as f:
            json.dump({"reglas": []}, f)
            
    with open(ARCHIVO_MEMORIA, "r") as f:
        datos = json.load(f)
        
    if accion == "leer":
        return "\n".join(datos["reglas"]) if datos["reglas"] else "No hay reglas previas."
    elif accion == "guardar" and nueva_regla:
        datos["reglas"].append(nueva_regla)
        with open(ARCHIVO_MEMORIA, "w") as f:
            json.dump(datos, f, indent=2)
        return "Guardado"

def escanear_catalogo_datos() -> str:
    """Lee todos los archivos en 'datasets' y genera un mapa relacional y estadístico."""
    if not os.path.exists(CARPETA_DATOS):
        os.makedirs(CARPETA_DATOS)
        return "La carpeta 'datasets' está vacía. Añade archivos CSV o Excel."
        
    archivos = glob.glob(f"{CARPETA_DATOS}/*.csv") + glob.glob(f"{CARPETA_DATOS}/*.xlsx")
    if not archivos:
        return "No se encontraron archivos CSV ni Excel en la carpeta."

    catalogo = []
    for ruta in archivos:
        nombre = os.path.basename(ruta)
        try:
            df = pd.read_csv(ruta) if ruta.endswith('.csv') else pd.read_excel(ruta)
            
            nulos = df.isnull().sum()[df.isnull().sum() > 0].to_dict()
            tipos = {col: str(df[col].dtype) for col in df.columns}
            muestra = df.head(2).to_dict(orient='records')
            
            catalogo.append(f"--- ARCHIVO: {nombre} ---\nFilas: {len(df)}\nTipos: {tipos}\nNulos detectados: {nulos}\nMuestra: {muestra}\n")
        except Exception as e:
            catalogo.append(f"--- ARCHIVO: {nombre} --- ERROR DE LECTURA: {str(e)}\n")
            
    return "\n".join(catalogo)