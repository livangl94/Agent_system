import asyncio
import aiohttp
import json
import pandas as pd
import numpy as np
import os
from typing import TypedDict, Dict, Any, List
from langgraph.graph import StateGraph, END

# ==========================================
# 1. MEMORIA A LARGO PLAZO Y DATOS MUESTRA
# ==========================================
ARCHIVO_MEMORIA = "reglas_negocio.json"
ARCHIVO_DATOS = "dataset_financiero.csv"

def inicializar_entorno():
    """Crea los archivos si no existen para que el script corra de inmediato."""
    if not os.path.exists(ARCHIVO_MEMORIA):
        with open(ARCHIVO_MEMORIA, "w") as f:
            json.dump({"reglas": [], "contexto_historico": []}, f)
            
    if not os.path.exists(ARCHIVO_DATOS):
        # Generamos un dataset con errores inyectados (nulos, outliers, tipos incorrectos)
        df = pd.DataFrame({
            "id_tx": ["TX1", "TX2", "TX3", "TX4", "TX5", "TX6"],
            "monto": [150.0, 200.0, 95000.0, np.nan, 175.5, 180.0], # Outlier en TX3, Nulo en TX4
            "departamento": ["IT", "IT", "Ventas", "IT", "RRHH", "IT"],
            "fecha": ["2026-10-01", "2026-10-02", "Texto Invalido", "2026-10-04", "2026-10-05", "2026-10-06"]
        })
        df.to_csv(ARCHIVO_DATOS, index=False)

def cargar_memoria() -> str:
    with open(ARCHIVO_MEMORIA, "r") as f:
        datos = json.load(f)
    return "\n".join(datos["reglas"]) if datos["reglas"] else "No hay reglas previas."

def guardar_regla(nueva_regla: str):
    with open(ARCHIVO_MEMORIA, "r") as f:
        datos = json.load(f)
    datos["reglas"].append(nueva_regla)
    with open(ARCHIVO_MEMORIA, "w") as f:
        json.dump(datos, f, indent=2)

# ==========================================
# 2. DEFINICIÓN DEL ESTADO DEL GRAFO
# ==========================================
class EstadoAnalisis(TypedDict):
    df_metadatos: str
    df_muestra: str
    memoria_reglas: str
    input_humano: str
    respuesta_agente: Dict[str, Any]
    fase: str # 'analisis_inicial', 'debate', 'ejecucion'

# ==========================================
# 3. CONEXIÓN SEGURA A OLLAMA (8GB VRAM LIMIT)
# ==========================================
vram_lock = asyncio.Lock()
OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO = "qwen2.5:14b"

async def inferir(prompt: str) -> Dict:
    payload = {
        "model": MODELO,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.1, # Baja temperatura para lógica estricta
        "format": "json"
    }
    async with vram_lock:
        async with aiohttp.ClientSession() as session:
            async with session.post(OLLAMA_URL, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    try:
                        return json.loads(data.get("response", "{}"))
                    except json.JSONDecodeError:
                        return {"error": "Fallo de parseo JSON"}
                return {"error": "Servidor no responde"}

# ==========================================
# 4. NODOS DEL SISTEMA
# ==========================================
def nodo_lector_datos(state: EstadoAnalisis):
    """(PANDAS) Perfila los datos matemáticamente y extrae metadatos para el LLM."""
    df = pd.read_csv(ARCHIVO_DATOS)
    
    # 1. Detección de nulos
    nulos = df.isnull().sum()[df.isnull().sum() > 0].to_dict()
    
    # 2. Detección estadística básica (Outliers en columnas numéricas)
    outliers = {}
    if pd.api.types.is_numeric_dtype(df['monto']):
        media = df['monto'].mean()
        std = df['monto'].std()
        anomalos = df[df['monto'] > (media + 2*std)]
        if not anomalos.empty:
            outliers['monto'] = f"Valores atípicos detectados en índices: {anomalos.index.tolist()} con valores {anomalos['monto'].tolist()}"

    metadatos = f"""
    - Columnas y tipos: {df.dtypes.to_dict()}
    - Total de filas: {len(df)}
    - Valores Nulos: {nulos}
    - Anomalías estadísticas detectadas: {outliers}
    """
    
    # Enviar solo una muestra (cabeza y filas con problemas) para contexto visual
    filas_problema = df[df.isnull().any(axis=1) | df.index.isin(anomalos.index if not anomalos.empty else [])]
    muestra = filas_problema.to_string()
    
    return {
        "df_metadatos": metadatos,
        "df_muestra": muestra,
        "memoria_reglas": cargar_memoria(),
        "fase": "analisis_inicial"
    }

async def nodo_agente_cognitivo(state: EstadoAnalisis):
    """(QWEN 2.5) Motor de razonamiento, toma de decisiones y debate."""
    
    prompt = f"""
    Eres un Científico de Datos y Auditor Senior.
    
    [MEMORIA CORPORATIVA (Reglas estrictas)]:
    {state['memoria_reglas']}
    
    [ESTADO DE LOS DATOS]:
    {state['df_metadatos']}
    Muestra de filas problemáticas:
    {state['df_muestra']}
    
    [ENTRADA DEL HUMANO]:
    "{state.get('input_humano', 'Inicia el análisis y reporta anomalías.')}"
    
    DIRECTRICES DE COMPORTAMIENTO:
    1. Si el humano pide algo que destruye datos (ej. "Pon 0 en todos los nulos" o "Ignora ese monto de 95000"), DEBES RECHAZARLO ("refutacion"). Explícale al humano por qué está mal basándote en la estadística y muéstrale la fila y columna exacta.
    2. Si el humano proporciona una regla válida de negocio (ej. "Los montos de 95000 son de compras corporativas anuales"), acéptala y guárdala ("aprobado_guardar").
    3. Si es tu primer análisis, detalla las anomalías ("propuesta_analisis").
    
    Responde estrictamente en JSON:
    {{
        "estado": "propuesta_analisis" | "refutacion" | "aprobado_guardar",
        "mensaje_al_humano": "Tu respuesta directa y profesional al especialista",
        "trazabilidad": "Explica la cadena de relación de los datos que miraste para concluir esto",
        "nueva_regla_para_memoria": "Solo si aplica guardar una nueva regla"
    }}
    """
    print("\n[Agente procesando...]")
    respuesta = await inferir(prompt)
    return {"respuesta_agente": respuesta}

def nodo_intervencion_humana(state: EstadoAnalisis):
    """(TERMINAL/UI) Pausa el grafo para que el especialista interactúe."""
    agente = state['respuesta_agente']
    print(f"\n AGENTE [{agente.get('estado', '').upper()}]:")
    print(f"Mensaje: {agente.get('mensaje_al_humano', '')}")
    print(f"Trazabilidad: {agente.get('trazabilidad', '')}")
    
    if agente.get("estado") == "aprobado_guardar" and agente.get("nueva_regla_para_memoria"):
        guardar_regla(agente["nueva_regla_para_memoria"])
        print(" [Sistema]: Memoria actualizada exitosamente.")
        return {"fase": "fin"} # Termina el ciclo si se resolvió
        
    print("\n--------------------------------------------------")
    print(" TU TURNO (Escribe una instrucción, corrige al agente, o escribe 'salir'):")
    input_humano = input("> ")
    
    if input_humano.lower() in ['salir', 'exit', 'quit']:
        return {"fase": "fin"}
        
    return {"input_humano": input_humano, "fase": "debate"}

# ==========================================
# 5. ORQUESTACIÓN DEL GRAFO (ENRUTAMIENTO)
# ==========================================
def enrutador(state: EstadoAnalisis):
    if state["fase"] == "fin":
        return END
    return "agente_cognitivo"

workflow = StateGraph(EstadoAnalisis)
workflow.add_node("lector_datos", nodo_lector_datos)
workflow.add_node("agente_cognitivo", nodo_agente_cognitivo)
workflow.add_node("interfaz_humana", nodo_intervencion_humana)

workflow.set_entry_point("lector_datos")
workflow.add_edge("lector_datos", "agente_cognitivo")
workflow.add_edge("agente_cognitivo", "interfaz_humana")
workflow.add_conditional_edges("interfaz_humana", enrutador)

app = workflow.compile()

# ==========================================
# 6. EJECUCIÓN DEL SISTEMA
# ==========================================
async def main():
    inicializar_entorno()
    estado_inicial = {
        "df_metadatos": "", "df_muestra": "", "memoria_reglas": "", 
        "input_humano": "", "respuesta_agente": {}, "fase": ""
    }
    
    print(" INICIANDO AUDITORÍA DE DATOS AUTÓNOMA...")
    async for output in app.astream(estado_inicial):
        pass # La impresión se maneja dentro de los nodos

if __name__ == "__main__":
    asyncio.run(main())