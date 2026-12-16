import asyncio
import aiohttp
import json
from typing import Dict

vram_lock = asyncio.Lock()
OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO = "qwen2.5:14b"

async def inferir_ollama(prompt: str) -> Dict:
    """Envía el prompt a Qwen asegurando que la RTX 4060 no se sature."""
    payload = {
        "model": MODELO,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.1,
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
                        return {"error": "Fallo de parseo JSON desde el LLM"}
                return {"error": f"Error HTTP {response.status}"}