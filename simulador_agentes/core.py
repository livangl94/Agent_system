import asyncio
import aiohttp
import json
from typing import TypedDict, Dict, Any
from langgraph.graph import StateGraph, END

# ==========================================
# 1. ESTADO DEL SISTEMA (LA MEMORIA COMPARTIDA)
# ==========================================
class EstadoSimulacion(TypedDict):
    perfil_cliente: str
    transaccion_generada: Dict[str, Any]
    errores: str

# ==========================================
# 2. GESTOR DE VRAM Y LLAMADA A OLLAMA
# ==========================================
vram_lock = asyncio.Lock()
OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO = "qwen2.5:14b" # modelo de ollama instalado

async def inferir_con_ollama(prompt: str, formato_json: bool = True) -> str:
    """Ejecuta la inferencia asegurando que solo un request use la GPU a la vez."""
    payload = {
        "model": MODELO,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.1
    }
    
    if formato_json:
        payload["format"] = "json" # Fuerza a Qwen a devolver un JSON válido

    async with vram_lock:
        async with aiohttp.ClientSession() as session:
            async with session.post(OLLAMA_URL, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("response", "{}")
                else:
                    return "{}"

# ==========================================
# 3. NODO: AGENTE EMISOR
# ==========================================
async def nodo_emisor(state: EstadoSimulacion):
    perfil = state.get("perfil_cliente", "Cliente promedio")
    
    prompt = f"""
    Eres un simulador de transacciones bancarias.
    Perfil del cliente: {perfil}.
    Genera UNA transacción realista en formato JSON con la siguiente estructura exacta:
    {{"monto": float, "cuenta_destino": "string", "concepto": "string"}}
    No incluyas texto adicional.
    """
    
    print("[Emisor] Pensando...")
    respuesta_cruda = await inferir_con_ollama(prompt)
    
    try:
        transaccion = json.loads(respuesta_cruda)
        return {"transaccion_generada": transaccion, "errores": ""}
    except json.JSONDecodeError:
        return {"errores": "El LLM alucinó y no devolvió un JSON válido."}

# ==========================================
# 4. CONSTRUCCIÓN DEL GRAFO
# ==========================================
workflow = StateGraph(EstadoSimulacion)
workflow.add_node("emisor", nodo_emisor)

workflow.set_entry_point("emisor")
workflow.add_edge("emisor", END)

app = workflow.compile()

# ==========================================
# 5. EJECUCIÓN DEL CICLO
# ==========================================
async def main():
    estado_inicial = {
        "perfil_cliente": "Ingeniero de software, gasta frecuentemente en tecnología y servidores",
        "transaccion_generada": {},
        "errores": ""
    }
    
    print("--- INICIANDO SIMULACIÓN FUNDACIONAL ---")
    async for output in app.astream(estado_inicial):
        for node_name, node_state in output.items():
            if node_state.get("errores"):
                print(f"Error: {node_state['errores']}")
            else:
                print(f"Transacción generada exitosamente: {json.dumps(node_state['transaccion_generada'], indent=2)}")

if __name__ == "__main__":
    asyncio.run(main())