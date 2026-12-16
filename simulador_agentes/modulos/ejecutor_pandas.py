import os
import glob
import pandas as pd
from pandas.api.types import is_numeric_dtype

def ejecutar_limpieza_agente(plan_limpieza):
    """
    Ignora si el LLM se equivoca. Lee físicamente la carpeta de entrada, 
    limpia todos los archivos con validación estricta de tipos y los guarda.
    """
    ruta_entrada = "datasets/"
    ruta_salida = "datasets_limpios/"
    
    os.makedirs(ruta_salida, exist_ok=True)
    print(f"\n [Motor Pandas] Iniciando limpieza física estricta...")
    
    archivos_reales = glob.glob(f"{ruta_entrada}*.csv") + glob.glob(f"{ruta_entrada}*.xlsx")
    
    if not archivos_reales:
        print(f" [ERROR] No hay ningún archivo en la carpeta '{ruta_entrada}'.")
        return
        
    for ruta_archivo in archivos_reales:
        nombre_archivo = os.path.basename(ruta_archivo)
        
        try:
            print(f"-> Procesando y limpiando: {nombre_archivo}")
            
            # 1. Leer el archivo
            if nombre_archivo.endswith('.csv'):
                df = pd.read_csv(ruta_archivo, sep=None, engine='python')
            else:
                df = pd.read_excel(ruta_archivo)
            
            # 2. Limpieza
            df = df.drop_duplicates()
            
            for col in df.columns:
                # VALIDACIÓN ROBUSTA: Verificamos si es matemáticamente un número
                if is_numeric_dtype(df[col]):
                    mediana = df[col].median()
                    # Si la columna entera estaba en blanco, la mediana da error (NaN). Ponemos 0.
                    if pd.isna(mediana):
                        df[col] = df[col].fillna(0)
                    else:
                        df[col] = df[col].fillna(mediana)
                else:
                    # Todo lo que NO sea número (texto, fechas, booleanos), asume "Desconocido"
                    df[col] = df[col].fillna("Desconocido")
            
            # 3. Guardado Forzado
            nombre_final = nombre_archivo.replace('.xlsx', '.csv')
            ruta_final = os.path.join(ruta_salida, nombre_final)
            
            df.to_csv(ruta_final, index=False)
            print(f" Archivo exportado físicamente en: {ruta_final}")
            
        except Exception as e:
            print(f" Error al procesar {nombre_archivo}: {e}")
            
    print(" [Motor Pandas] Limpieza finalizada con éxito.\n")