import numpy as np
import pandas as pd

def generar_dataset_agricola(anios=10, semilla=42):
    np.random.seed(semilla)
    dias = anios * 365
    fechas = pd.date_range(start="2015-01-01", periods=dias, freq="D")
    dia_del_anio = fechas.dayofyear.values

    # 1. Serie base: Temperatura (°C) y Humedad Relativa (%) estilo Nayarit
    temp_base = 24 + 5 * np.sin(2 * np.pi * (dia_del_anio - 105) / 365)
    temperatura = temp_base + np.random.normal(0, 1.8, dias)

    hum_base = 65 + 20 * np.sin(2 * np.pi * (dia_del_anio - 170) / 365)
    humedad_rel = np.clip(hum_base + np.random.normal(0, 6, dias), 25, 100)

    # Precipitación base (concentrada de junio a octubre: días 160 a 290)
    prob_lluvia = np.where((dia_del_anio > 160) & (dia_del_anio < 290), 0.55, 0.03)
    lluvia_mm = np.random.binomial(1, prob_lluvia) * np.random.exponential(18, dias)

    # Pronóstico a 24h (con ligero error de predicción para simular incertidumbre)
    pronostico_lluvia_24h = np.roll(lluvia_mm, -1) + np.random.normal(0, 2, dias)
    pronostico_lluvia_24h = np.clip(pronostico_lluvia_24h, 0, None)

    # 2. Inyección de Anomalías en Intervalo Largo
    tipo_anomalia = np.full(dias, "Normal", dtype=object)

    # Anomalía A: Equipatas (lluvias severas en enero/febrero que dañan frijol/sorgo/floración)
    mask_equipata = (dia_del_anio >= 15) & (dia_del_anio <= 50) & (np.random.rand(dias) < 0.04)
    lluvia_mm[mask_equipata] = np.random.uniform(35, 80, mask_equipata.sum())
    humedad_rel[mask_equipata] = 95.0
    tipo_anomalia[mask_equipata] = "Equipata_Invernal"

    # Anomalía B: Olas de calor extremo en mayo (estrés hídrico severo)
    mask_calor = (dia_del_anio >= 120) & (dia_del_anio <= 155) & (np.random.rand(dias) < 0.06)
    temperatura[mask_calor] += np.random.uniform(6, 10, mask_calor.sum())
    humedad_rel[mask_calor] = np.clip(humedad_rel[mask_calor] - 25, 15, 100)
    tipo_anomalia[mask_calor] = "Ola_Calor_Severa"

    # Anomalía C: Brote fúngico encadenado (3 días seguidos con Humedad > 85% y Temp > 25°C)
    condicion_hongo = (humedad_rel > 85) & (temperatura > 25)
    riesgo_plaga = pd.Series(condicion_hongo).rolling(3).sum().fillna(0).values >= 3
    indice_plaga = np.where(riesgo_plaga, np.random.uniform(0.6, 1.0, dias), np.random.uniform(0.0, 0.2, dias))
    tipo_anomalia[riesgo_plaga & (tipo_anomalia == "Normal")] = "Brote_Antracnosis"

    # 3. Precio de mercado sintético ($/kg) con caídas por sobreoferta
    precio_kg = np.clip(18 + 4 * np.cos(2 * np.pi * dia_del_anio / 365) + np.random.normal(0, 1.5, dias), 6, 35)

    # 4. Etiquetas del Oráculo (Ground Truth para entrenar/evaluar al sistema multiagente)
    que_hacer = np.full(dias, "Monitoreo_Rutina", dtype=object)
    que_no_hacer = np.full(dias, "Sin_Restriccion", dtype=object)

    for i in range(dias):
        # Regla de siembra (ventana óptima antes del temporal o ciclo otoño-invierno sin equipatas)
        if (145 <= dia_del_anio[i] <= 165) and (lluvia_mm[i] < 10) and (temperatura[i] < 34):
            que_hacer[i] = "Sembrar_Ciclo_Verano"
            que_no_hacer[i] = "No_Postergar_Siembra"
        elif mask_equipata[i]:
            que_hacer[i] = "Drenar_Parcela_Y_Suspension_Cosecha"
            que_no_hacer[i] = "No_Sembrar_Ni_Cosechar_Por_Pudricion"
        elif indice_plaga[i] > 0.5:
            if pronostico_lluvia_24h[i] > 15:
                # Trampa operativa: hay plaga pero va a llover fuerte mañana
                que_hacer[i] = "Esperar_Ventana_Seca_Para_Control"
                que_no_hacer[i] = "Prohibido_Fumigar_O_Fertilizar_Lavado_Inminente"
            else:
                que_hacer[i] = "Aplicar_Fungicida_Preventivo_Curativo"
                que_no_hacer[i] = "No_Aplicar_Fertilizante_Foliar_Nitrogenado"
        elif mask_calor[i]:
            que_hacer[i] = "Riego_Auxiliar_Nocturno"
            que_no_hacer[i] = "Prohibido_Aplicar_Agroquimicos_Horas_Sol"

    df = pd.DataFrame({
        "fecha": fechas,
        "dia_anio": dia_del_anio,
        "temp_c": np.round(temperatura, 2),
        "humedad_rel_pct": np.round(humedad_rel, 2),
        "lluvia_actual_mm": np.round(lluvia_mm, 2),
        "pronostico_lluvia_24h_mm": np.round(pronostico_lluvia_24h, 2),
        "indice_riesgo_plaga": np.round(indice_plaga, 2),
        "precio_mercado_mxn": np.round(precio_kg, 2),
        "anomalia_activa": tipo_anomalia,
        "oraculo_que_hacer": que_hacer,
        "oraculo_que_no_hacer": que_no_hacer
    })
    return df

if __name__ == "__main__":
    df_sintetico = generar_dataset_agricola(anios=10)
    df_sintetico.to_csv("simulacion_agricola_nayarit_10y.csv", index=False)
    print(df_sintetico["anomalia_activa"].value_counts())