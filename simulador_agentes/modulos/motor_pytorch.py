import os
import requests
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class RedNeuronalEmpresarial(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 16) # Espacio latente: Los "nichos"
        )
        self.predictor = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 1) # Predicción de productividad o valor
        )

    def forward(self, x):
        nichos = self.encoder(x)
        prediccion = self.predictor(nichos)
        return nichos, prediccion

def fusionar_y_preparar_datos(carpeta="datasets_limpios/"):
    """
    Lee los CSVs, los une y convierte texto a números mediante Label Encoding 
    para evitar el colapso de la memoria RAM (OOM Killer).
    """
    import os
    import pandas as pd
    
    archivos = [f for f in os.listdir(carpeta) if f.endswith('.csv')]
    if not archivos:
        return None
        
    df_maestro = pd.DataFrame()
    for archivo in archivos:
        ruta = os.path.join(carpeta, archivo)
        print(f"Acoplando: {archivo}...")
        # low_memory=False soluciona el warning de mixed types
        #df_temp = pd.read_csv(ruta, sep=None, engine='python', low_memory=False)
        df_temp = pd.read_csv(ruta, low_memory=False)
        df_maestro = pd.concat([df_maestro, df_temp], ignore_index=True)
    
    print(f" Matriz bruta creada. Filas: {df_maestro.shape[0]}, Columnas: {df_maestro.shape[1]}")
    
    # 1. Filtro Anti-Colapso: Eliminar columnas de texto con demasiados valores únicos (IDs, descripciones)
    for col in df_maestro.columns:
        if df_maestro[col].dtype == 'object':
            df_maestro[col] = df_maestro[col].astype(str) # Forzar a string por los mixed types
            if df_maestro[col].nunique() > 50: # Si hay más de 50 categorías, es ruido para la red
                df_maestro = df_maestro.drop(columns=[col])
                
    # 2. Rellenar nulos de forma segura
    for col in df_maestro.columns:
        if df_maestro[col].dtype == 'object':
            df_maestro[col] = df_maestro[col].fillna("Desconocido")
        else:
            df_maestro[col] = df_maestro[col].fillna(0)

    # 3. Label Encoding (La clave para salvar la RAM)
    # Transforma texto ("Ventas", "Marketing") en números enteros (0, 1) en la misma columna
    for col in df_maestro.columns:
        if df_maestro[col].dtype == 'object':
            df_maestro[col] = df_maestro[col].astype('category').cat.codes

    # Convertir todo a tensores flotantes para PyTorch
    df_maestro = df_maestro.astype(float)
    print(f" Matriz optimizada para PyTorch. Filas: {df_maestro.shape[0]}, Columnas: {df_maestro.shape[1]}")
    
    return df_maestro

def expulsar_ollama_de_vram(nombre_modelo="qwen2.5:14b"):
    """Envía una señal a la API local de Ollama para descargar el modelo de la gráfica."""
    print(f"\n [VRAM] Solicitando a Ollama que libere la tarjeta gráfica...")
    try:
        requests.post("http://localhost:11434/api/generate", json={
            "model": nombre_modelo,
            "keep_alive": 0 # 0 segundos = Expulsión inmediata
        })
        print(" [VRAM] Gráfica liberada con éxito.")
    except Exception as e:
        print(f" [VRAM] No se pudo contactar a Ollama: {e}")

def entrenar_y_guardar_modelo(df_fusionado, columna_objetivo, epocas=100):
    """
    Fase Offline: Libera VRAM, entrena a máxima velocidad en GPU y devuelve la memoria.
    """
    if columna_objetivo not in df_fusionado.columns:
        columna_objetivo = df_fusionado.columns[-1]

    X = df_fusionado.drop(columns=[columna_objetivo]).values
    y = df_fusionado[columna_objetivo].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3)
    
    # 1. EXPULSAR A QWEN Y TOMAR LA GRÁFICA
    # Asegúrate de que el nombre coincida con el que usas en llm_motor.py
    expulsar_ollama_de_vram("qwen2.5:14b") 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ [Hardware] Aceleración de PyTorch en: {device.type.upper()}")
    
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).view(-1, 1).to(device)
    
    modelo = RedNeuronalEmpresarial(input_dim=X.shape[1]).to(device)
    criterio = nn.MSELoss()
    optimizador = optim.Adam(modelo.parameters(), lr=0.01)
    
    print(f" [Motor Deep Learning] Iniciando entrenamiento por {epocas} épocas...")
    
    # 2. BUCLE DE ENTRENAMIENTO ACELERADO
    for epoca in range(epocas):
        optimizador.zero_grad()
        _, predicciones = modelo(X_train_t)
        perdida = criterio(predicciones, y_train_t)
        perdida.backward()
        optimizador.step()
        
        if (epoca + 1) % 10 == 0:
            print(f"    Época [{epoca+1}/{epocas}] - Error Matemático (Loss): {perdida.item():.4f}")
    
    # 3. DEVOLVER EL MODELO A LA RAM NORMAL Y LIMPIAR LA GRÁFICA
    modelo = modelo.to("cpu")
    if device.type == 'cuda':
        torch.cuda.empty_cache() # Destruye los tensores y devuelve la VRAM al sistema
        print(" [VRAM] PyTorch ha limpiado y devuelto la tarjeta gráfica.")
    
    os.makedirs("modelos_guardados", exist_ok=True)
    torch.save(modelo.state_dict(), "modelos_guardados/cerebro_empresarial.pth")
    joblib.dump(scaler, "modelos_guardados/scaler.pkl")
    joblib.dump(list(df_fusionado.columns), "modelos_guardados/columnas.pkl")
    
    print(" [Motor Deep Learning] Memoria guardada exitosamente.")
    return perdida.item(), X.shape[1]

def inferir_datos_online(datos_nuevos_df, input_dim):
    """
    Fase Online: Carga el cerebro en milisegundos y extrae nichos y predicciones.
    """
    modelo = RedNeuronalEmpresarial(input_dim)
    modelo.load_state_dict(torch.load("modelos_guardados/cerebro_empresarial.pth", weights_only=True))
    modelo.eval() # Apagar modo entrenamiento
    
    scaler = joblib.load("modelos_guardados/scaler.pkl")
    X_scaled = scaler.transform(datos_nuevos_df.values)
    X_t = torch.FloatTensor(X_scaled)
    
    with torch.no_grad():
        nichos_latentes, predicciones = modelo(X_t)
        
    return nichos_latentes.numpy(), predicciones.numpy()