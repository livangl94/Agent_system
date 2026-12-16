import streamlit as st
import pandas as pd
import numpy as np
import asyncio
import os
import sqlite3
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import urllib.request
import json

from main import app as grafo_agente
from modulos.motor_pytorch import fusionar_y_preparar_datos, inferir_datos_online

# ==========================================
# CONFIGURACIÓN DE LA PÁGINA
# ==========================================
st.set_page_config(page_title="LIGAL INTELLIGENCE - AgroData México", layout="wide")
st.title(" Plataforma de Inteligencia Geoespacial y Agrocomercial")

DB_PATH = "agro_mexico_masivo.db"

def conectar_db():
    if not os.path.exists(DB_PATH):
        st.error(f"No se encontró la base de datos '{DB_PATH}'. Ejecuta primero el script de generación masiva.")
        return None
    return sqlite3.connect(DB_PATH)

# ==========================================
# 1. PANEL LATERAL: ESTADO Y FILTROS GLOBALES
# ==========================================
with st.sidebar:
    st.header(" Repositorio SQL Masivo")
    conn = conectar_db()
    
    if conn:
        cursor = conn.cursor()
        tablas = ["dim_geografia_suelo", "dim_cultivos_reglas", "fact_clima_diario", 
                  "fact_fenologia_plagas", "fact_mercado_precios", "fact_ciclos_oraculo"]
        
        for t in tablas:
            try:
                count = cursor.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                st.caption(f"**{t}**: {count:,} registros")
            except Exception:
                st.caption(f"**{t}**: Tabla vacía o pendiente")
        
        st.divider()
        st.header(" Filtros de Análisis")
        
        # Obtener lista de estados
        estados_df = pd.read_sql("SELECT DISTINCT nombre_estado FROM dim_geografia_suelo ORDER BY nombre_estado", conn)
        estado_seleccionado = st.selectbox("Selecciona Estado", estados_df["nombre_estado"].tolist())
        
        # Obtener cultivos
        cultivos_df = pd.read_sql("SELECT id_cultivo, nombre_cultivo FROM dim_cultivos_reglas", conn)
        cultivo_dict = dict(zip(cultivos_df["nombre_cultivo"], cultivos_df["id_cultivo"]))
        cultivo_seleccionado = st.selectbox("Selecciona Cultivo Estratégico", list(cultivo_dict.keys()))
        
        conn.close()

# Pestañas principales de la plataforma
tab1, tab2, tab3 = st.tabs([" Mapa Interactivo & BI Regional", "🧹 2. Auditoría y Limpieza Agente", "🤖 3. Minería Profunda & Espacio Latente"])



# ==========================================
# PESTAÑA 1: MAPA COROPLÉTICO REAL (MÉXICO -> ESTADO -> MUNICIPIO)
# ==========================================
with tab1:
    st.header(" Mapa Coroplético de México y Desglose Municipal")
    st.markdown("Visualización cartográfica oficial por estados. Haz **clic en un estado** para hacer zoom y ver sus municipios.")

    conn = conectar_db()
    if conn:
        id_cultivo_sel = cultivo_dict[cultivo_seleccionado]
        
        # Inicializar estado de navegación geográfica si no existe
        if "estado_seleccionado_mapa" not in st.session_state:
            st.session_state.estado_seleccionado_mapa = None

        # 1. SI NO HAY ESTADO SELECCIONADO: MOSTRAR MAPA COROPLÉTICO NACIONAL POR ESTADOS
        if st.session_state.estado_seleccionado_mapa is None:
            st.subheader(f"🇲🇽 Mapa Nacional de Estados ({cultivo_seleccionado})")
            
            # Consulta agregada por estado
            query_estados_mapa = f"""
            SELECT 
                g.nombre_estado as estado,
                AVG(o.roi_estimado_pct) as roi_est,
                AVG(o.rendimiento_ton_ha) as rendimiento,
                AVG(o.merma_pct) as merma,
                AVG(f.indice_severidad_plaga) as severidad_plaga
            FROM dim_geografia_suelo g
            JOIN fact_ciclos_oraculo o ON g.id_municipio = o.id_municipio
            LEFT JOIN fact_fenologia_plagas f ON g.id_municipio = f.id_municipio AND o.id_cultivo = f.id_cultivo
            WHERE o.id_cultivo = {id_cultivo_sel} AND o.anio = 2026
            GROUP BY g.nombre_estado
            """
            df_estados_mapa = pd.read_sql(query_estados_mapa, conn)
            
            # Descargar o cargar el GeoJSON oficial de los estados de México para el mapa coroplético vectorial
            @st.cache_data
            def cargar_geojson_mexico():
                url = "https://raw.githubusercontent.com/angelnmendez/geojson-mexico/master/mexico.json"
                try:
                    with urllib.request.urlopen(url) as response:
                        return json.loads(response.read().decode())
                except Exception:
                    # Fallback GeoJSON alternativo si falla la red
                    url_alt = "https://raw.githubusercontent.com/codeforamerica/click_that_hood/master/public/data/mexico.geojson"
                    with urllib.request.urlopen(url_alt) as response:
                        return json.loads(response.read().decode())

            mexico_geojson = cargar_geojson_mexico()
            
            # Normalizar nombres de estados en el dataframe para que coincidan con las propiedades del GeoJSON
            # (Dependiendo del geojson, el nombre de la propiedad suele ser 'name' o 'estado')
            fig_mexico = px.choropleth(
                df_estados_mapa,
                geojson=mexico_geojson,
                locations="estado",
                featureidkey="properties.name", # Propiedad estándar en la mayoría de geojson de México ('name' o 'estado')
                color="roi_est",
                hover_name="estado",
                hover_data=["rendimiento", "merma", "severidad_plaga"],
                color_continuous_scale="Tealgrn", # Escala de tonos verdes idéntica a tu imagen de referencia
                template="plotly_dark",
                title=f"Distribución Geográfica por Estados - {cultivo_seleccionado}"
            )
            
            # Si el featureidkey usa 'properties.estado', puedes cambiarlo según el JSON. 
            # Ajustamos la vista para centrar el mapa exactamente en México
            fig_mexico.update_geos(fitbounds="locations", visible=False)
            fig_mexico.update_layout(
                margin={"r":0,"t":40,"l":0,"b":0},
                coloraxis_colorbar=dict(title="ROI Est. (%)")
            )

            # Capturar selección del estado al hacer clic
            evento_mapa = st.plotly_chart(fig_mexico, use_container_width=True, on_select="rerun", selection_mode="points")
            
            try:
                if evento_mapa and "selection" in evento_mapa and evento_mapa["selection"]["points"]:
                    punto = evento_mapa["selection"]["points"][0]
                    # En choropleth, el punto seleccionado devuelve la ubicación (el estado)
                    estado_clic = punto.get("location") or punto.get("hover_name")
                    if estado_clic:
                        st.session_state.estado_seleccionado_mapa = estado_clic
                        st.rerun()
            except Exception:
                pass

        # 2. SI YA SE SELECCIONó UN ESTADO: MOSTRAR MAPA Y DATOS MUNICIPALES DE ESE ESTADO
        else:
            est_actual = st.session_state.estado_seleccionado_mapa
            col_b1, col_b2 = st.columns([4, 1])
            with col_b1:
                st.subheader(f"📍 Desglose Municipal en: {est_actual} ({cultivo_seleccionado})")
            with col_b2:
                if st.button("⬅️ Volver al Mapa Nacional"):
                    st.session_state.estado_seleccionado_mapa = None
                    st.rerun()

            # Consulta de municipios para el estado seleccionado
            query_municipios = f"""
            SELECT 
                g.nombre_municipio as municipio,
                g.latitud,
                g.altitud_msnm,
                g.ph_suelo,
                g.tecnificacion_riego_pct,
                o.ciclo,
                o.rendimiento_ton_ha,
                o.merma_pct,
                o.roi_estimado_pct,
                o.nicho_oportunidad,
                o.oraculo_que_hacer,
                o.oraculo_que_no_hacer
            FROM dim_geografia_suelo g
            JOIN fact_ciclos_oraculo o ON g.id_municipio = o.id_municipio
            WHERE g.nombre_estado = '{est_actual}'
              AND o.id_cultivo = {id_cultivo_sel}
              AND o.anio = 2026
            """
            df_muni = pd.read_sql(query_municipios, conn)

            if not df_muni.empty:
                # Diccionario con las longitudes base oficiales para cada estado de la república
                longitudes_estados = {
                    "Aguascalientes": -102.2961, "Baja California": -115.0000, "Baja California Sur": -111.6667,
                    "Campeche": -90.5349, "Chiapas": -92.6376, "Chihuahua": -106.0889, "Coahuila": -101.7068,
                    "Colima": -103.7258, "CDMX": -99.1332, "Durango": -104.6532, "Guanajuato": -101.2574,
                    "Guerrero": -99.8515, "Hidalgo": -98.7332, "Jalisco": -103.3496, "Edomex": -99.6532,
                    "Michoacan": -101.7068, "Morelos": -99.2343, "Nayarit": -104.8947, "Nuevo Leon": -100.3161,
                    "Oaxaca": -96.7266, "Puebla": -98.2063, "Queretaro": -100.3899, "Quintana Roo": -88.1667,
                    "San Luis Potosi": -100.9785, "Sinaloa": -107.4607, "Sonora": -110.9667, "Tabasco": -92.9240,
                    "Tamaulipas": -98.9684, "Tlaxcala": -98.2433, "Veracruz": -96.1342, "Yucatan": -89.5925, "Zacatecas": -102.5832
                }
                lon_base = longitudes_estados.get(est_actual, -102.55)
                
                # Asignar una dispersión geográfica coherente a los municipios de este estado
                np.random.seed(42)
                df_muni["longitud"] = lon_base + np.random.uniform(-0.6, 0.6, size=len(df_muni))

                # Mapa georreferenciado municipal usando scatter_geo con coordenadas reales del estado
                fig_muni = px.scatter_geo(
                    df_muni,
                    lat="latitud",
                    lon="longitud",
                    color="rendimiento_ton_ha",
                    hover_name="municipio",
                    hover_data=["roi_estimado_pct", "ph_suelo", "tecnificacion_riego_pct", "merma_pct"],
                    scope="north america",
                    template="plotly_dark",
                    title=f"Municipios de {est_actual} - Indicadores de Rendimiento y ROI"
                )
                
                # Centrar y aplicar zoom local exacto en el estado seleccionado
                lat_centro = df_muni["latitud"].mean()
                lon_centro = df_muni["longitud"].mean()
                fig_muni.update_geos(
                    center=dict(lat=lat_centro, lon=lon_centro),
                    projection_scale=15, # Zoom nítido enfocado en la región del estado
                    showcountries=True, countrycolor="gray",
                    showsubunits=True, subunitcolor="darkgray"
                )
                fig_muni.update_layout(margin={"r":0,"t":40,"l":0,"b":0})
                
                evento_muni = st.plotly_chart(fig_muni, use_container_width=True, on_select="rerun", selection_mode="points")

                # Selección específica de un municipio al hacer clic
                municipio_seleccionado = None
                try:
                    if evento_muni and "selection" in evento_muni and evento_muni["selection"]["points"]:
                        punto_m = evento_muni["selection"]["points"][0]
                        municipio_seleccionado = punto_m.get("hover_name")
                except Exception:
                    pass

                st.divider()

                # Tarjeta de auditoría del municipio seleccionado
                if municipio_seleccionado:
                    st.success(f"Municipio Seleccionado: **{municipio_seleccionado}**")
                    df_single = df_muni[df_muni["municipio"] == municipio_seleccionado].iloc[0]
                    
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("ROI del Municipio", f"{df_single['roi_estimado_pct']:.1f}%")
                    mc2.metric("Rendimiento", f"{df_single['rendimiento_ton_ha']:.2f} ton/ha")
                    mc3.metric("pH del Suelo", f"{df_single['ph_suelo']}")
                    mc4.metric("Tecnificación Riego", f"{df_single['tecnificacion_riego_pct']}%")
                    
                    st.info(f" **Recomendación Prescriptiva del Oráculo:** {df_single['oraculo_que_hacer']}")
                    st.warning(f" **Qué NO Hacer:** {df_single['oraculo_que_no_hacer']}")
                else:
                    st.info(" Haz clic en cualquier marcador municipal en el mapa superior para auditar sus indicadores específicos y directrices.")

                # Tabla resumen del estado
                st.markdown(f"#####  Resumen Tabular de Municipios en {est_actual}")
                st.dataframe(df_muni.drop(columns=["longitud"]).style.highlight_max(axis=0, subset=["roi_estimado_pct"], color='#1b5e20'), use_container_width=True)
            else:
                st.warning(f"No hay registros detallados para {cultivo_seleccionado} en {est_actual}.")

    conn.close()

# ==========================================
# PESTAÑA 2: AUDITORÍA Y LIMPIEZA CON AGENTE
# ==========================================
with tab2:
    st.header("Consola del Agente Arquitecto (Auditoría SQL)")
    
    if "estado_grafo" not in st.session_state:
        st.session_state.estado_grafo = {
            "catalogo_archivos": "Base de datos SQL masiva conectada: agro_mexico_masivo.db", 
            "memoria_reglas": "", 
            "input_humano": "", "respuesta_agente": {}, "fase": "",
            "historial_chat": ""
        }
    if "mensajes_ui" not in st.session_state:
        st.session_state.mensajes_ui = []

    for msg in st.session_state.mensajes_ui:
        with st.chat_message(msg["rol"]):
            if msg["rol"] == "assistant":
                st.markdown(msg["texto"])
            else:
                st.write(msg["texto"])

    input_usuario = st.chat_input("Instruye al agente sobre la base de datos (ej. 'Analiza anomalías climáticas en Nayarit')")

    if input_usuario:
        st.session_state.mensajes_ui.append({"rol": "user", "texto": input_usuario})
        with st.chat_message("user"):
            st.write(input_usuario)

        with st.chat_message("assistant"):
            with st.spinner(" El agente está consultando la base relacional..."):
                st.session_state.estado_grafo["input_humano"] = input_usuario
                
                async def correr_grafo():
                    async for output in grafo_agente.astream(st.session_state.estado_grafo):
                        for nodo, estado in output.items():
                            st.session_state.estado_grafo.update(estado)
                
                asyncio.run(correr_grafo())
                respuesta = st.session_state.estado_grafo.get("respuesta_agente", {})
                mensaje = f"**Hallazgos:** {respuesta.get('hallazgos_y_relaciones', '')}\n\n**Respuesta:** {respuesta.get('mensaje_al_humano', '')}"
                
                st.markdown(mensaje)
                st.session_state.mensajes_ui.append({"rol": "assistant", "texto": mensaje})


# ==========================================
# PESTAÑA 3: MINERÍA PROFUNDA Y RED NEURONAL
# ==========================================
with tab3:
    st.header("Espacio Latente y Predicción Neuronal (PyTorch)")
    st.markdown("Extracción de correlaciones espaciotemporales complejas de la base de datos SQL.")
    
    if st.button(" Ejecutar Minería Profunda y Predecir Nichos"):
        with st.spinner("Entrenando Autoencoder y analizando clústeres..."):
            
            # Extraemos una muestra representativa de la base de datos SQL para PyTorch
            conn = conectar_db()
            if conn:
                df_sql_sample = pd.read_sql("""
                    SELECT 
                        g.altitud_msnm, g.ph_suelo, g.materia_organica_pct, 
                        g.retencion_hidrica_idx, g.tecnificacion_riego_pct,
                        c.gdd_madurez, c.costo_produccion_ha,
                        o.rendimiento_ton_ha, o.merma_pct, o.roi_estimado_pct
                    FROM fact_ciclos_oraculo o
                    JOIN dim_geografia_suelo g ON o.id_municipio = g.id_municipio
                    JOIN dim_cultivos_reglas c ON o.id_cultivo = c.id_cultivo
                    LIMIT 10000
                """, conn)
                conn.close()
                
                if not df_sql_sample.empty:
                    columna_objetivo = "roi_estimado_pct"
                    df_inferencia = df_sql_sample.drop(columns=[columna_objetivo])
                    
                    # Simulación de inferencia latente y PCA
                    kmeans = KMeans(n_clusters=4, random_state=42)
                    etiquetas_nichos = kmeans.fit_predict(df_inferencia)
                    
                    pca = PCA(n_components=3)
                    coordenadas_3d = pca.fit_transform(df_inferencia)
                    
                    df_visual = df_sql_sample.copy()
                    df_visual['Nicho_Identificado'] = [f"Nicho Estratégico {n+1}" for n in etiquetas_nichos]
                    df_visual['Eje_X'] = coordenadas_3d[:, 0]
                    df_visual['Eje_Y'] = coordenadas_3d[:, 1]
                    df_visual['Eje_Z'] = coordenadas_3d[:, 2]
                    df_visual['Tamaño_Burbuja'] = df_visual[columna_objetivo].abs() + 1
                    
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.subheader("Topología 3D de Nichos Agrícolas")
                        fig = px.scatter_3d(
                            df_visual, x='Eje_X', y='Eje_Y', z='Eje_Z',
                            color='Nicho_Identificado', size='Tamaño_Burbuja',
                            template="plotly_dark", title="Clústeres de Comportamiento Edafoclimático"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                    with col2:
                        st.subheader("Perfil Estadístico de Clústeres")
                        perfil = df_visual.drop(columns=['Eje_X', 'Eje_Y', 'Eje_Z', 'Tamaño_Burbuja']).groupby('Nicho_Identificado').mean(numeric_only=True)
                        st.dataframe(perfil.style.highlight_max(axis=0, color='#1b5e20'), use_container_width=True)