import asyncio
from typing import TypedDict, Dict, Any
from langgraph.graph import StateGraph, END

from modulos.llm_motor import inferir_ollama
from modulos.datos_memoria import escanear_catalogo_datos, gestionar_memoria
from modulos.ejecutor_pandas import ejecutar_limpieza_agente
from modulos.motor_pytorch import fusionar_y_preparar_datos, entrenar_y_guardar_modelo

class EstadoAnalisis(TypedDict):
    catalogo_archivos: str
    memoria_reglas: str
    input_humano: str
    respuesta_agente: Dict[str, Any]
    fase: str
    historial_chat: str  # NUEVO CAMPO DE MEMORIA

def nodo_explorador(state: EstadoAnalisis):
    catalogo = escanear_catalogo_datos()
    memoria = gestionar_memoria("leer")
    
    if "vacía" in catalogo or "No se encontraron" in catalogo:
        return {"fase": "fin"}
        
    return {"catalogo_archivos": catalogo, "memoria_reglas": memoria, "fase": "analisis"}

async def nodo_agente(state: EstadoAnalisis):
    historial = state.get("historial_chat", "")
    
    prompt = f"""
    Eres un Científico de Datos Arquitecto.
    
    [REGLAS HISTÓRICAS DE LA EMPRESA]:
    {state.get('memoria_reglas', 'No hay reglas previas.')}
    
    [DATOS DESCUBIERTOS]:
    {state.get('catalogo_archivos', 'Catálogo vacío.')}
    
    [HISTORIAL DE ESTA CONVERSACIÓN]:
    {historial if historial else "Primera interacción. No hay historial previo."}
    
    [INSTRUCCIÓN ACTUAL DEL USUARIO]:
    "{state.get('input_humano', 'Haz un análisis inicial y propón un plan.')}"
    
    REGLAS DE DECISIÓN ESTRICTAS:
    1. Si el humano ordena alterar datos incorrectamente, recházalo (estado: "refutacion").
    2. Si el humano pide modificar tu plan de limpieza (ej. "separa la fecha", "no imputes"), ajusta el bloque "acciones_limpieza" a lo que pidió y mantén el estado en "propuesta_limpieza".
    3. CRÍTICO: Si el humano aprueba el plan (ej. "sí procede", "ok", "hazlo"), DEBES cambiar el "estado" a "ejecutar_limpieza".
    4. CRÍTICO: Si el humano pide "entrenar red", "minería profunda", "busca nichos" o "predicciones", DEBES cambiar el "estado" a "ejecutar_mineria". NO propongas limpieza.
    
    Responde estrictamente en JSON:
    {{
        "estado": "propuesta_limpieza" | "refutacion" | "ejecutar_limpieza" | "ejecutar_mineria",
        "hallazgos_y_relaciones": "Análisis de los datos.",
        "mensaje_al_humano": "Explica tu plan, confirma la limpieza, o aprueba el inicio del entrenamiento neuronal.",
        "acciones_limpieza": {{
            // Tus acciones aquí, pero SI el estado es "ejecutar_limpieza", repite las acciones del plan.
        }}
    }}
    """
    respuesta = await inferir_ollama(prompt)
    return {"respuesta_agente": respuesta}

def nodo_humano(state: EstadoAnalisis):
    """Prepara la respuesta para Streamlit, actualiza el historial y pausa el grafo."""
    agente = state.get('respuesta_agente', {})
    historial_actual = state.get('historial_chat', '')
    input_usuario = state.get('input_humano', '')
    
    # Acumulamos lo que se dijo en esta ronda
    nuevo_historial = f"{historial_actual}\nHumano: {input_usuario}\nAgente propuso estado: {agente.get('estado')}\n"
    
    if "error" in agente:
        return {"fase": "fin", "historial_chat": nuevo_historial}

    if agente.get("estado") == "ejecutar_limpieza":
        return {"fase": "ejecucion_limpieza", "historial_chat": nuevo_historial}
        
    # NUEVA CONDICIÓN: Enruta hacia el entrenamiento profundo
    if agente.get("estado") == "ejecutar_mineria":
        return {"fase": "fase_mineria", "historial_chat": nuevo_historial}
        
    if agente.get("estado") == "aprobado_guardar" and agente.get("nueva_regla"):
        gestionar_memoria("guardar", agente["nueva_regla"])
        return {"fase": "fin", "historial_chat": nuevo_historial}
        
    # Pausa el grafo para que la web (Streamlit) pueda mostrar el resultado y tomar el control
    return {"fase": "esperar_UI", "historial_chat": nuevo_historial}

def nodo_ejecutor_limpieza(state: EstadoAnalisis):
    """Nodo final: Ejecuta el JSON aprobado y termina."""
    acciones = state.get('respuesta_agente', {}).get("acciones_limpieza", {})
    ejecutar_limpieza_agente(acciones)
    return {"fase": "fin"}

def nodo_mineria_profunda(state: EstadoAnalisis):
    """Ejecuta el entrenamiento pesado de la red neuronal offline."""
    print("\n [Sistema] Iniciando Minería Profunda... Fusionando datos limpios...")
    df_fusionado = fusionar_y_preparar_datos("datasets_limpios/")
    
    if df_fusionado is None or df_fusionado.empty:
        state["respuesta_agente"] = {"mensaje_al_humano": " No hay archivos en datasets_limpios/ para entrenar. Ejecuta limpieza primero."}
        return {"fase": "esperar_UI"}
        
    perdida, input_dim = entrenar_y_guardar_modelo(df_fusionado, df_fusionado.columns[-1], epocas=100)
    
    # Se reescribe la respuesta del agente para notificar a la interfaz web
    state["respuesta_agente"] = {
        "mensaje_al_humano": f" **Red Neuronal Entrenada.** \nEl sistema procesó {input_dim} variables. Se generó la memoria matemática (Loss: {perdida:.4f}). El Cerebro Empresarial está guardado y listo para inferencias instantáneas."
    }
    return {"fase": "esperar_UI"}

def enrutador(state: EstadoAnalisis):
    fase = state.get("fase")
    if fase in ["fin", "esperar_UI"]:
        return END  
    elif fase == "ejecucion_limpieza":
        return "nodo_ejecutor_limpieza"
    elif fase == "fase_mineria":
        return "nodo_mineria_profunda"
    else:
        return "nodo_agente"

def enrutador_inicio(state: EstadoAnalisis):
    return END if state.get("fase") == "fin" else "nodo_agente"

# Compilación del grafo
workflow = StateGraph(EstadoAnalisis)
workflow.add_node("explorador", nodo_explorador)
workflow.add_node("nodo_agente", nodo_agente)
workflow.add_node("nodo_humano", nodo_humano)
workflow.add_node("nodo_ejecutor_limpieza", nodo_ejecutor_limpieza)
workflow.add_node("nodo_mineria_profunda", nodo_mineria_profunda)

workflow.set_entry_point("explorador")
workflow.add_conditional_edges("explorador", enrutador_inicio)
workflow.add_edge("nodo_agente", "nodo_humano")
workflow.add_conditional_edges("nodo_humano", enrutador)
workflow.add_edge("nodo_ejecutor_limpieza", END)
workflow.add_edge("nodo_mineria_profunda", END)

app = workflow.compile()

if __name__ == "__main__":
    pass # El script ya no se autoejecuta en terminal, solo vive para Streamlit