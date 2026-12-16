import os
import sqlite3
import numpy as np
import pandas as pd

def crear_esquema_sql(conn):
    cursor = conn.cursor()
    cursor.executescript("""
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;

    CREATE TABLE IF NOT EXISTS dim_geografia_suelo (
        id_municipio INTEGER PRIMARY KEY,
        id_estado INTEGER,
        nombre_estado TEXT,
        nombre_municipio TEXT,
        macro_region_agro TEXT,
        latitud REAL,
        altitud_msnm INTEGER,
        ph_suelo REAL,
        materia_organica_pct REAL,
        retencion_hidrica_idx REAL,
        tecnificacion_riego_pct REAL,
        meses_temporada_seca TEXT,
        meses_temporada_lluvia TEXT,
        cultivos_optimos_seca TEXT
    );

    CREATE TABLE IF NOT EXISTS dim_cultivos_reglas (
        id_cultivo INTEGER PRIMARY KEY,
        nombre_cultivo TEXT,
        gdd_madurez INTEGER,
        temp_min_critica REAL,
        temp_max_critica REAL,
        umbral_humedad_plaga REAL,
        costo_produccion_ha REAL,
        meses_siembra_optima TEXT,
        meses_cosecha_por_area TEXT,
        aptitud_temporada_seca TEXT,
        plaga_principal TEXT,
        plaga_secundaria TEXT,
        meses_criticos_plaga TEXT,
        causa_anual_plaga TEXT
    );

    CREATE TABLE IF NOT EXISTS fact_clima_diario (
        id_municipio INTEGER,
        fecha TEXT,
        anio INTEGER,
        mes INTEGER,
        nombre_mes TEXT,
        temporada_hidrica TEXT,
        semana INTEGER,
        temp_max_c REAL,
        temp_min_c REAL,
        humedad_rel_pct REAL,
        lluvia_mm REAL,
        evapotranspiracion_mm REAL,
        anomalia_climatica TEXT,
        FOREIGN KEY(id_municipio) REFERENCES dim_geografia_suelo(id_municipio)
    );

    CREATE TABLE IF NOT EXISTS fact_fenologia_plagas (
        id_municipio INTEGER,
        id_cultivo INTEGER,
        anio INTEGER,
        mes INTEGER,
        semana INTEGER,
        etapa_fenologica TEXT,
        es_mes_cosecha INTEGER,
        humedad_suelo_pct REAL,
        plaga_activa_mes TEXT,
        causa_brote_actual TEXT,
        indice_severidad_plaga REAL,
        riesgo_lavado_insumo INTEGER,
        FOREIGN KEY(id_municipio) REFERENCES dim_geografia_suelo(id_municipio),
        FOREIGN KEY(id_cultivo) REFERENCES dim_cultivos_reglas(id_cultivo)
    );

    CREATE TABLE IF NOT EXISTS fact_mercado_precios (
        id_estado INTEGER,
        id_cultivo INTEGER,
        anio INTEGER,
        mes INTEGER,
        semana INTEGER,
        volumen_oferta_ton REAL,
        precio_mayoreo_mxn REAL,
        saturacion_mercado INTEGER,
        ventana_arbitraje INTEGER
    );

    CREATE TABLE IF NOT EXISTS fact_ciclos_oraculo (
        id_municipio INTEGER,
        id_cultivo INTEGER,
        anio INTEGER,
        ciclo TEXT,
        meses_cosecha_ciclo TEXT,
        plaga_dominante_ciclo TEXT,
        rendimiento_ton_ha REAL,
        merma_pct REAL,
        roi_estimado_pct REAL,
        nicho_oportunidad TEXT,
        oraculo_que_hacer TEXT,
        oraculo_que_no_hacer TEXT,
        FOREIGN KEY(id_municipio) REFERENCES dim_geografia_suelo(id_municipio),
        FOREIGN KEY(id_cultivo) REFERENCES dim_cultivos_reglas(id_cultivo)
    );
    """)
    conn.commit()

def obtener_regimen_regional(nombre_estado):
    noroeste_norte = ["Baja California", "Baja California Sur", "Sonora", "Sinaloa", "Chihuahua", "Coahuila", "Nuevo Leon", "Durango", "Zacatecas", "San Luis Potosi", "Tamaulipas"]
    pacifico_occidente = ["Nayarit", "Jalisco", "Colima", "Michoacan", "Guerrero", "Aguascalientes", "Guanajuato", "Queretaro"]
    sur_golfo = ["Chiapas", "Oaxaca", "Tabasco", "Veracruz", "Campeche", "Yucatan", "Quintana Roo"]

    if nombre_estado in noroeste_norte:
        return (
            "Noroeste_Y_Norte_Arido",
            "Octubre a Junio (9 meses secos; lluvias concentradas en monzon Jul-Sep)",
            "Julio a Septiembre",
            "Jitomate, Chile_Verde y Frijol bajo riego tecnificado; Sorgo forrajero resistente a sequia",
            [10, 11, 12, 1, 2, 3, 4, 5, 6]
        )
    elif nombre_estado in pacifico_occidente:
        return (
            "Pacifico_Y_Occidente_Subhumedo",
            "Noviembre a Mayo (Estiaje marcado con riesgo de equipatas en Ene-Feb)",
            "Junio a Octubre",
            "Frijol (humedad residual Nov-Feb), Sorgo de primavera, Jitomate/Chile en riego y floracion de Mango/Aguacate",
            [11, 12, 1, 2, 3, 4, 5]
        )
    elif nombre_estado in sur_golfo:
        return (
            "Sur_Sureste_Tropical_Humedo",
            "Febrero a Abril (Seca corta o 'Cuaresma')",
            "Mayo a Enero",
            "Maiz de humedad residual (Tornamil), Cosecha de Cafe, Corte de Cana_Azucar y Mango temprano",
            [2, 3, 4]
        )
    else:
        return (
            "Altiplano_Centro_Templado",
            "Noviembre a Abril (Seca fria con riesgo de heladas)",
            "Mayo a Octubre",
            "Berries en macrotunel, Hortalizas con riego de auxilio y preparacion de tierras en descanso",
            [11, 12, 1, 2, 3, 4]
        )

def poblar_base_masiva(db_path="agro_mexico_masivo.db", anios=50, anio_fin=2026, semilla=42):
    if os.path.exists(db_path):
        os.remove(db_path)

    np.random.seed(semilla)
    conn = sqlite3.connect(db_path)
    crear_esquema_sql(conn)

    anio_inicio = anio_fin - anios + 1
    print(f"Configurando simulacion historica de {anios} años: {anio_inicio} -> {anio_fin}")

    estados = [
        "Aguascalientes", "Baja California", "Baja California Sur", "Campeche", "Chiapas",
        "Chihuahua", "Coahuila", "Colima", "CDMX", "Durango", "Guanajuato", "Guerrero",
        "Hidalgo", "Jalisco", "Edomex", "Michoacan", "Morelos", "Nayarit", "Nuevo Leon",
        "Oaxaca", "Puebla", "Queretaro", "Quintana Roo", "San Luis Potosi", "Sinaloa",
        "Sonora", "Tabasco", "Tamaulipas", "Tlaxcala", "Veracruz", "Yucatan", "Zacatecas"
    ]

    nombres_meses = {
        1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
        7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
    }

    # 1. Poblar dim_geografia_suelo (Conservando columnas originales + calendarios de secas por area)
    geo_rows = []
    mapa_meses_secos_muni = {}
    muni_id = 1
    for idx_est, est in enumerate(estados, start=1):
        lat_base = 16.0 + (idx_est / 32.0) * 14.0
        macro_reg, txt_seca, txt_lluvia, cult_seca, lista_meses_secos = obtener_regimen_regional(est)
        for m in range(1, 31):
            mapa_meses_secos_muni[muni_id] = set(lista_meses_secos)
            geo_rows.append((
                muni_id, idx_est, est, f"{est}_Zona_{m:02d}", macro_reg,
                round(lat_base + np.random.uniform(-0.8, 0.8), 4),
                int(np.random.choice([50, 450, 1200, 2100], p=[0.3, 0.3, 0.25, 0.15])),
                round(np.random.normal(6.6, 0.7), 2),
                round(np.clip(np.random.normal(2.8, 1.1), 0.5, 6.0), 2),
                round(np.random.uniform(0.4, 0.95), 2),
                round(np.random.uniform(15.0, 90.0), 1),
                txt_seca, txt_lluvia, cult_seca
            ))
            muni_id += 1

    df_geo = pd.DataFrame(geo_rows, columns=[
        "id_municipio", "id_estado", "nombre_estado", "nombre_municipio", "macro_region_agro",
        "latitud", "altitud_msnm", "ph_suelo", "materia_organica_pct",
        "retencion_hidrica_idx", "tecnificacion_riego_pct",
        "meses_temporada_seca", "meses_temporada_lluvia", "cultivos_optimos_seca"
    ])
    df_geo.to_sql("dim_geografia_suelo", conn, if_exists="append", index=False)

    # 2. Poblar dim_cultivos_reglas (Conservando originales + cosecha por area, plagas por mes y causa anual)
    cultivos = [
        (1, "Aguacate", 2200, 4.0, 36.0, 80.0, 85000,
         "Mayo-Junio (Inicio lluvias) o Octubre-Noviembre (Con riego)",
         "Nayarit/Jalisco: Sep-Dic | Michoacan: Oct-Abr (Flor Loca/Normal) | Edomex/Morelos: Nov-Feb",
         "Requiere riego de auxilio en Marzo-Mayo para evitar aborto de fruto durante estiaje",
         "Antracnosis (Colletotrichum)", "Trips y Barrenador de ramas",
         "Trips: Feb-May (Seca) | Antracnosis y Barrenador: Jul-Oct (Lluvias)",
         "En secas (Feb-May) el polen y baja humedad disparan Trips en floracion; en lluvias (Jul-Oct) HR > 80% germina esporas de Antracnosis en fruto"),

        (2, "Mango", 2500, 8.0, 40.0, 82.0, 62000,
         "Plantacion: Junio-Julio | Induccion floral: Octubre-Diciembre (En secas)",
         "Chiapas/Oaxaca: Feb-Abr | Guerrero/Michoacan: Mar-May | Nayarit: May-Jul | Sinaloa: Jun-Ago",
         "Alta aptitud en secas: necesita estres hidrico en Nov-Ene para inducir floracion uniforme",
         "Mosca de la Fruta (Anastrepha)", "Antracnosis y Cenicilla polvorienta",
         "Cenicilla: Ene-Mar (Noches frias/humedas) | Mosca y Antracnosis: May-Ago (Calor + Lluvias)",
         "Rocío invernal (Ene-Mar) quema paniculas por Cenicilla; al subir calor y lluvias en May-Ago emergen pupas de Mosca en suelo coincidiendo con madurez"),

        (3, "Frijol", 1100, 7.0, 34.0, 78.0, 24000,
         "Otoño-Invierno (Seca): Octubre-Noviembre | Primavera-Verano: Junio-Julio",
         "Nayarit/Sinaloa (OI): Feb-Mar | Zacatecas/Durango/Chihuahua (PV): Oct-Nov",
         "Cultivo estrella de temporada seca en Nayarit/Sinaloa aprovechando humedad residual de Octubre",
         "Moho Blanco (Sclerotinia) y Roya", "Mosca Blanca y Picudo del ejote",
         "Mosca Blanca: Nov-Dic (Seca calida) | Moho Blanco: Ene-Feb (Equipatas) | Roya: Ago-Sep",
         "Calor seco otoñal multiplica Mosca Blanca transmisora de virosis; si caen equipatas en Ene-Feb el agua estancada pudre tallo por Sclerotinia"),

        (4, "Maiz_Grano", 1450, 6.0, 37.0, 85.0, 32000,
         "Primavera-Verano (Temporal): Junio-Julio | Otoño-Invierno (Riego): Noviembre-Diciembre",
         "Sinaloa/Sonora (OI): May-Jun | Jalisco/Bajio/Edomex (PV): Nov-Ene | Chiapas: Oct-Dic",
         "En temporada seca solo viable con riego rodado/goteo (Sinaloa/Nayarit) o humedad residual",
         "Gusano Cogollero (Spodoptera frugiperda)", "Gusano Elotero y Pudricion de mazorca (Fusarium)",
         "Cogollero: Jun-Ago y Dic-Feb (Etapa vegetativa V3-V8) | Fusarium: Sep-Oct (Cierre de lluvias)",
         "Sequia intraestival (canicula en Jul-Ago) debilita la planta y acelera el ciclo reproductivo del Cogollero en el cogollo tierno"),

        (5, "Sorgo", 1350, 8.0, 39.0, 88.0, 26000,
         "Otoño-Invierno (Seca): Noviembre-Enero | Primavera-Verano: Junio-Julio",
         "Tamaulipas: May-Jun | Nayarit/Sinaloa: Abr-May | Bajio (Guanajuato/Michoacan): Oct-Nov",
         "Maxima tolerancia a temporada seca; ideal cuando los embalses estan bajos o suelos alcalinos",
         "Pulgon Amarillo (Melanaphis sacchari)", "Mosquita de la panoja y Ergot",
         "Pulgon Amarillo: Feb-May (Calor seco de estiaje) | Mosquita: Ago-Sep",
         "Altas temperaturas sin lluvia en primavera (Mar-May) eliminan hongos entomopatogenos naturales, causando explosion exponencial de Pulgon Amarillo"),

        (6, "Jitomate", 1600, 9.0, 35.0, 75.0, 110000,
         "Noroeste/Occidente: Septiembre-Noviembre | Altiplano/Centro: Marzo-Mayo",
         "Sinaloa/Nayarit/BCS: Ene-Abr (Exportacion invierno) | San Luis Potosi/Jalisco/Michoacan: Jun-Oct",
         "Excelente en temporada seca bajo riego por goteo; menor incidencia fungica que en verano",
         "Tizon Tardio (Phytophthora infestans)", "Mosca Blanca (Bemisia tabaci) y Paratrioza",
         "Mosca Blanca/Paratrioza: Feb-May (Calor seco) | Tizon Tardio: Ene-Feb (Frentes frios humedos) y Jul-Sep",
         "Equipatas o neblinas densas en Ene-Feb con 15-22°C detonan Tizon Tardio en 48h; calor seco de Abril dispara vectores virales (Mosca Blanca)"),

        (7, "Chile_Verde", 1550, 9.0, 36.0, 76.0, 95000,
         "Otoño-Invierno: Septiembre-Noviembre | Primavera-Verano: Febrero-Abril",
         "Sinaloa/Nayarit: Dic-Abr | Chihuahua/Zacatecas/San Luis Potosi: Jul-Oct",
         "Muy rentable en temporada seca con acolchado plastico y fertirriego en costas del Pacifico",
         "Picudo del Chile (Anthonomus eugenii)", "Marchitez por Phytophthora (Secadera) y Mosca Blanca",
         "Picudo: Ene-Abr (Floracion/Fructificacion en seca) | Secadera: Jul-Sep (Suelos saturados)",
         "El Picudo oviposita dentro de botones florales durante los meses calidos y secos; en lluvias el exceso de agua asfixia raiz y activa Phytophthora"),

        (8, "Berries", 1800, 2.0, 31.0, 72.0, 180000,
         "Plantacion/Poda: Mayo-Julio para programar produccion de otoño-invierno-primavera",
         "Michoacan/Jalisco/Nayarit: Nov-May (Ventana de exportacion USA) | Baja California: Ene-Jun",
         "Su cosecha principal ocurre integramente en los meses de seca (Nov-May) bajo macrotunel",
         "Moho Gris (Botrytis cinerea)", "Araña Roja (Tetranychus urticae) y Trips",
         "Araña Roja/Trips: Feb-May (Polvo y baja HR) | Botrytis: Dic-Feb (Lluvias invernales) y Jun-Jul",
         "El ambiente seco y polvoriento de primavera rompe el control biologico y dispara Araña Roja; cualquier lluvia invernal pudre fruta madura por Botrytis"),

        (9, "Cana_Azucar", 3100, 10.0, 41.0, 86.0, 54000,
         "Siembra plantilla: Septiembre-Noviembre o Mayo-Junio (Ciclo de 12 a 15 meses)",
         "Zafra Nacional (Veracruz, Jalisco, Nayarit, SLP, Morelos, Chiapas): Noviembre a Mayo",
         "La cosecha (Zafra) exige obligatoriamente meses de seca (Nov-May) para concentrar sacarosa (Brix)",
         "Mosca Pinta o Salivazo (Aeneolamia)", "Barrenador del tallo (Diatraea)",
         "Mosca Pinta: Jul-Sep (Pleno temporal de lluvias) | Barrenador: Todo el año con pico en Mar-Jun",
         "Los huevos diapausicos de Mosca Pinta en el suelo eclosionan masivamente con las primeras lluvias fuertes de Junio-Julio al subir la humedad edafica"),

        (10, "Cafe", 2400, 5.0, 32.0, 80.0, 48000,
         "Transplante a campo: Junio-Julio (Con suelo humedo de inicio de temporal)",
         "Cosecha Cereza (Chiapas, Veracruz, Oaxaca, Puebla, Nayarit): Octubre a Marzo",
         "En meses de seca (Nov-Mar) ocurre la cosecha y el reposo hidrico previo a la floracion de Abril",
         "Roya del Cafeto (Hemileia vastatrix)", "Broca del Cafe (Hypothenemus hampei)",
         "Roya: Jul-Nov (Humedad alta y salpique de lluvia) | Broca: May-Ago (Transicion seca-lluvia)",
         "Las primeras lluvias de Mayo activan el vuelo de la Broca hacia frutos nuevos; de Julio a Octubre el salpique de agua dispersa esporas de Roya bajo sombra")
    ]
    pd.DataFrame(cultivos, columns=[
        "id_cultivo", "nombre_cultivo", "gdd_madurez", "temp_min_critica",
        "temp_max_critica", "umbral_humedad_plaga", "costo_produccion_ha",
        "meses_siembra_optima", "meses_cosecha_por_area", "aptitud_temporada_seca",
        "plaga_principal", "plaga_secundaria", "meses_criticos_plaga", "causa_anual_plaga"
    ]).to_sql("dim_cultivos_reglas", conn, if_exists="append", index=False)

    # Diccionario rapido de meses de cosecha y plagas para cruzar en fact_fenologia_plagas
    reglas_feno_cultivo = {
        1: {"cosecha": {9, 10, 11, 12, 1, 2}, "plaga_seca": "Trips_Floral", "plaga_lluvia": "Antracnosis_Y_Barrenador",
            "causa_seca": "Baja humedad y polen en floracion (Feb-May)", "causa_lluvia": "Humedad >80% y salpique de esporas (Jul-Oct)"},
        2: {"cosecha": {4, 5, 6, 7}, "plaga_seca": "Cenicilla_Panicula", "plaga_lluvia": "Mosca_De_La_Fruta_Y_Antracnosis",
            "causa_seca": "Rocio nocturno invernal sobre floracion (Ene-Mar)", "causa_lluvia": "Calor humedo acelera pupas en fruta madura (May-Ago)"},
        3: {"cosecha": {2, 3, 10, 11}, "plaga_seca": "Mosca_Blanca_Virosis", "plaga_lluvia": "Moho_Blanco_Sclerotinia",
            "causa_seca": "Temperaturas calidas en estiaje multiplican vector", "causa_lluvia": "Exceso de humedad en suelo por equipatas o temporal"},
        6: {"cosecha": {1, 2, 3, 4, 7, 8, 9}, "plaga_seca": "Mosca_Blanca_Y_Paratrioza", "plaga_lluvia": "Tizon_Tardio_Phytophthora",
            "causa_seca": "Calor seco primaveral acelera ciclo de insectos chupadores", "causa_lluvia": "Agua libre en hoja con temperaturas frescas/templadas"}
    }

    # Fechas exactas desde anio_inicio hasta el 31 de diciembre de anio_fin (2026)
    fechas_totales = pd.date_range(start=f"{anio_inicio}-01-01", end=f"{anio_fin}-12-31", freq="D")
    semanas_unicas = np.arange(1, 53)
    mes_de_semana = np.clip(((semanas_unicas - 1) // 4) + 1, 1, 12)
    cultivos_principales = [1, 2, 3, 6]

    for anio in range(anio_inicio, anio_fin + 1):
        print(f"Generando e insertando lote del año {anio} ({anio - anio_inicio + 1}/{anios})...")
        fechas_anio = fechas_totales[fechas_totales.year == anio]
        n_dias = len(fechas_anio)
        dia_anio = fechas_anio.dayofyear.values
        meses_dia = fechas_anio.month.values
        nombres_mes_dia = [nombres_meses[m] for m in meses_dia]
        semanas_dia = np.clip(fechas_anio.isocalendar().week.values, 1, 52)
        choque_pacifico = (anio % 3 == 0)

        # 3. Poblar fact_clima_diario
        clima_lote = []
        for row in df_geo.itertuples():
            efecto_altitud = -0.006 * row.altitud_msnm
            t_max = 29 + efecto_altitud + 6 * np.sin(2 * np.pi * (dia_anio - 110) / 365) + np.random.normal(0, 1.8, n_dias)
            t_min = t_max - np.random.uniform(9, 14, n_dias)
            hum = np.clip(62 + 22 * np.sin(2 * np.pi * (dia_anio - 175) / 365) + np.random.normal(0, 6, n_dias), 20, 100)

            meses_secos_muni = mapa_meses_secos_muni[row.id_municipio]
            es_mes_seco = np.isin(meses_dia, list(meses_secos_muni))
            temp_hidrica = np.where(es_mes_seco, "Temporada_Seca", "Temporada_Lluvias")

            p_lluvia = np.where(es_mes_seco, 0.03, 0.52)
            lluvia = np.random.binomial(1, p_lluvia) * np.random.exponential(16, n_dias)
            anomalia = np.full(n_dias, "Normal", dtype=object)

            if choque_pacifico and row.id_estado in [25, 26]:
                mask_helada = (dia_anio >= 20) & (dia_anio <= 45) & (np.random.rand(n_dias) < 0.15)
                t_min[mask_helada] = np.random.uniform(-2.0, 2.0, mask_helada.sum())
                anomalia[mask_helada] = "Helada_Severa_Noroeste"

            if row.id_estado in [14, 18]:
                mask_eq = (dia_anio >= 30) & (dia_anio <= 55) & (np.random.rand(n_dias) < 0.05)
                lluvia[mask_eq] = np.random.uniform(40, 85, mask_eq.sum())
                hum[mask_eq] = 96.0
                anomalia[mask_eq] = "Equipata_Invernal"

            et0 = np.clip(0.15 * t_max * (100 - hum) / 25, 1.0, 9.5)

            clima_lote.append(pd.DataFrame({
                "id_municipio": row.id_municipio,
                "fecha": fechas_anio.strftime("%Y-%m-%d"),
                "anio": anio,
                "mes": meses_dia,
                "nombre_mes": nombres_mes_dia,
                "temporada_hidrica": temp_hidrica,
                "semana": semanas_dia,
                "temp_max_c": np.round(t_max, 2),
                "temp_min_c": np.round(t_min, 2),
                "humedad_rel_pct": np.round(hum, 2),
                "lluvia_mm": np.round(lluvia, 2),
                "evapotranspiracion_mm": np.round(et0, 2),
                "anomalia_climatica": anomalia
            }))

        df_clima_anio = pd.concat(clima_lote, ignore_index=True)
        df_clima_anio.to_sql("fact_clima_diario", conn, if_exists="append", index=False, chunksize=50000)

        # 4. Poblar fact_fenologia_plagas (Con mes, cosecha activa, plaga especifica del mes y por que ocurre)
        grid_feno = pd.MultiIndex.from_product(
            [df_geo["id_municipio"].values, cultivos_principales, [anio], semanas_unicas],
            names=["id_municipio", "id_cultivo", "anio", "semana"]
        ).to_frame().reset_index(drop=True)

        n_feno = len(grid_feno)
        sem_f = grid_feno["semana"].values
        mes_f = np.clip(((sem_f - 1) // 4) + 1, 1, 12)
        cult_f = grid_feno["id_cultivo"].values

        grid_feno["mes"] = mes_f
        grid_feno["etapa_fenologica"] = np.select(
            [sem_f <= 12, sem_f <= 26, sem_f <= 40],
            ["Siembra_Vegetativo", "Floracion", "Fructificacion"],
            default="Cosecha_Reposo"
        )

        es_cosecha = np.zeros(n_feno, dtype=int)
        plaga_mes = np.full(n_feno, "Incidencia_Baja_Controlada", dtype=object)
        causa_mes = np.full(n_feno, "Condiciones_Termohidricas_Estables", dtype=object)

        hum_suelo = np.round(np.clip(55 + 25 * np.sin(2 * np.pi * (sem_f - 25) / 52) + np.random.normal(0, 5, n_feno), 15, 100), 1)
        es_epoca_lluvia_sem = (mes_f >= 6) & (mes_f <= 10)

        for c_id, info_c in reglas_feno_cultivo.items():
            mask_c = (cult_f == c_id)
            es_cosecha[mask_c & np.isin(mes_f, list(info_c["cosecha"]))] = 1

            # Brote de plaga de lluvia (hongos/mosca por alta humedad)
            mask_brote_lluvia = mask_c & es_epoca_lluvia_sem & (hum_suelo > 75)
            plaga_mes[mask_brote_lluvia] = info_c["plaga_lluvia"]
            causa_mes[mask_brote_lluvia] = info_c["causa_lluvia"]

            # Brote de plaga de seca (vectores/trips/cenicilla en meses secos)
            mask_brote_seca = mask_c & (~es_epoca_lluvia_sem) & (hum_suelo < 52)
            plaga_mes[mask_brote_seca] = info_c["plaga_seca"]
            causa_mes[mask_brote_seca] = info_c["causa_seca"]

        grid_feno["es_mes_cosecha"] = es_cosecha
        grid_feno["humedad_suelo_pct"] = hum_suelo
        grid_feno["plaga_activa_mes"] = plaga_mes
        grid_feno["causa_brote_actual"] = causa_mes
        grid_feno["indice_severidad_plaga"] = np.round(
            np.where(plaga_mes != "Incidencia_Baja_Controlada", np.random.uniform(0.55, 0.98, n_feno), np.random.uniform(0.02, 0.25, n_feno)), 2
        )
        grid_feno["riesgo_lavado_insumo"] = np.where((sem_f >= 24) & (sem_f <= 40) & (np.random.rand(n_feno) < 0.35), 1, 0)

        cols_feno_orden = [
            "id_municipio", "id_cultivo", "anio", "mes", "semana", "etapa_fenologica",
            "es_mes_cosecha", "humedad_suelo_pct", "plaga_activa_mes", "causa_brote_actual",
            "indice_severidad_plaga", "riesgo_lavado_insumo"
        ]
        grid_feno[cols_feno_orden].to_sql("fact_fenologia_plagas", conn, if_exists="append", index=False, chunksize=50000)

        # 5. Poblar fact_mercado_precios (Con columna mes)
        mercado_rows = []
        for id_est in range(1, 33):
            for id_cult in range(1, 11):
                for idx_s, sem in enumerate(semanas_unicas):
                    mes_actual = int(mes_de_semana[idx_s])
                    escasez_noroeste = choque_pacifico and (10 <= sem <= 18) and (id_cult in [3, 6, 7])
                    vol = np.random.normal(450, 80) * (0.45 if escasez_noroeste else 1.0)
                    precio_base = 18.0 + 5.0 * np.cos(2 * np.pi * sem / 52.0)
                    precio = precio_base * (2.1 if escasez_noroeste else 1.0) + np.random.normal(0, 1.2)
                    mercado_rows.append((
                        id_est, id_cult, anio, mes_actual, int(sem),
                        round(max(vol, 50.0), 1), round(max(precio, 6.0), 2),
                        1 if vol > 550 else 0,
                        1 if escasez_noroeste else 0
                    ))
        pd.DataFrame(mercado_rows, columns=[
            "id_estado", "id_cultivo", "anio", "mes", "semana",
            "volumen_oferta_ton", "precio_mayoreo_mxn", "saturacion_mercado", "ventana_arbitraje"
        ]).to_sql("fact_mercado_precios", conn, if_exists="append", index=False, chunksize=50000)

        # 6. Poblar fact_ciclos_oraculo (Con meses de cosecha y plaga dominante por ciclo)
        oraculo_rows = []
        for row in df_geo.itertuples():
            for id_cult in cultivos_principales:
                for ciclo in ["Otoño-Invierno", "Primavera-Verano"]:
                    if ciclo == "Otoño-Invierno":
                        meses_cos_ciclo = "Enero a Abril (Cosecha de temporada seca)"
                        plaga_dom = reglas_feno_cultivo[id_cult]["plaga_seca"]
                    else:
                        meses_cos_ciclo = "Julio a Noviembre (Cosecha de temporal/verano)"
                        plaga_dom = reglas_feno_cultivo[id_cult]["plaga_lluvia"]

                    if choque_pacifico and row.id_estado in [14, 18] and ciclo == "Otoño-Invierno" and id_cult in [3, 6]:
                        nicho = "Arbitraje_Escasez_Noroeste"
                        hacer = "Adelantar_Siembra_Octubre_En_Seca_Con_Humedad_Residual_Y_Controlar_" + plaga_dom
                        no_hacer = "No_Vender_En_Contrato_Fijo_Previo_A_Marzo_Ni_Descuidar_Riego_Auxilio"
                        roi = round(np.random.uniform(110.0, 185.0), 1)
                        merma = round(np.random.uniform(4.0, 9.0), 1)
                    elif row.ph_suelo > 7.5 and row.tecnificacion_riego_pct < 35.0:
                        nicho = "Riesgo_Bloqueo_Nutricional"
                        hacer = "Aplicar_Enmienda_Acida_Y_Sembrar_Sorgo_En_Meses_Secos"
                        no_hacer = "Prohibido_Sembrar_Berries_O_Aguacate_Y_Evitar_Fertilizante_Alcalino"
                        roi = round(np.random.uniform(-25.0, 8.0), 1)
                        merma = round(np.random.uniform(28.0, 55.0), 1)
                    else:
                        nicho = "Operacion_Estandar"
                        hacer = "Monitoreo_Fenologico_Y_Control_Preventivo_Contra_" + plaga_dom
                        no_hacer = "No_Aplicar_Agroquimicos_Con_Pronostico_Lluvia_Mayor_15mm"
                        roi = round(np.random.uniform(22.0, 48.0), 1)
                        merma = round(np.random.uniform(8.0, 16.0), 1)

                    oraculo_rows.append((
                        row.id_municipio, id_cult, anio, ciclo,
                        meses_cos_ciclo, plaga_dom,
                        round(np.random.uniform(8.0, 24.0), 2), merma, roi,
                        nicho, hacer, no_hacer
                    ))

        pd.DataFrame(oraculo_rows, columns=[
            "id_municipio", "id_cultivo", "anio", "ciclo",
            "meses_cosecha_ciclo", "plaga_dominante_ciclo",
            "rendimiento_ton_ha", "merma_pct", "roi_estimado_pct", "nicho_oportunidad",
            "oraculo_que_hacer", "oraculo_que_no_hacer"
        ]).to_sql("fact_ciclos_oraculo", conn, if_exists="append", index=False, chunksize=50000)

    # 7. Crear índices de consulta rápida para el sistema multiagente
    print("Construyendo índices SQL...")
    cursor = conn.cursor()
    cursor.executescript("""
    CREATE INDEX IF NOT EXISTS idx_clima_muni_anio_mes ON fact_clima_diario(id_municipio, anio, mes, semana);
    CREATE INDEX IF NOT EXISTS idx_feno_muni_anio_mes ON fact_fenologia_plagas(id_municipio, id_cultivo, anio, mes, es_mes_cosecha);
    CREATE INDEX IF NOT EXISTS idx_mercado_est_anio_mes ON fact_mercado_precios(id_estado, id_cultivo, anio, mes, semana);
    CREATE INDEX IF NOT EXISTS idx_oraculo_nicho ON fact_ciclos_oraculo(id_municipio, id_cultivo, anio, nicho_oportunidad);
    """)
    conn.commit()

    # 8. Verificación de conteo de filas por tabla
    tablas = [
        "dim_geografia_suelo", "dim_cultivos_reglas", "fact_clima_diario",
        "fact_fenologia_plagas", "fact_mercado_precios", "fact_ciclos_oraculo"
    ]
    print(f"\nResumen de la base de datos generada ({anio_inicio}-{anio_fin}):")
    for t in tablas:
        conteo = cursor.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f" - {t}: {conteo:,} registros")

    conn.close()
    print("\nBase de datos lista en disco.")

if __name__ == "__main__":
    # Si pones anios=50 y anio_fin=2026, genera de 1977 a 2026
    # Si pones anios=10 y anio_fin=2026, genera de 2017 a 2026
    poblar_base_masiva(anios=70, anio_fin=2026)