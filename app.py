
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import csv
import html

from pathlib import Path
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =====================================================
# CONFIGURACIÓN
# =====================================================

BASE = Path(__file__).resolve().parent
RUTA_MODELO = BASE / "modelo" / "footix_cnn.keras"
RUTA_CLASES = BASE / "modelo" / "clases_footix.json"
RUTA_EQUIPOS = BASE / "equipos.csv"

st.set_page_config(
    page_title="FOOTIX | Football Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# DISEÑO FUTURISTA
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;600;700;800&family=Rajdhani:wght@400;500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 50% -15%, #123d68 0%, transparent 48%),
        linear-gradient(145deg, #030914 0%, #07172b 48%, #020812 100%);
    color: #edf7ff;
    font-family: 'Rajdhani', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, p, label {
    color: #edf7ff !important;
}

h1, h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
}

.hero {
    position: relative;
    overflow: hidden;
    text-align: center;
    padding: 48px 20px 42px 20px;
    margin-bottom: 28px;
    border: 1px solid rgba(42, 178, 255, 0.35);
    border-radius: 22px;
    background:
        linear-gradient(110deg, rgba(8, 29, 55, 0.96), rgba(5, 17, 34, 0.94)),
        radial-gradient(circle at center, #145b91, transparent);
    box-shadow: 0 0 35px rgba(0, 145, 255, 0.12),
                inset 0 0 35px rgba(0, 145, 255, 0.06);
}

.hero:before {
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    border: 1px solid rgba(66, 200, 255, 0.12);
    border-radius: 50%;
    top: -150px;
    left: -80px;
}

.hero:after {
    content: "";
    position: absolute;
    width: 300px;
    height: 300px;
    border: 1px solid rgba(66, 200, 255, 0.12);
    border-radius: 50%;
    bottom: -220px;
    right: -80px;
}

.hero-tag {
    color: #42c8ff;
    font-family: 'Orbitron', sans-serif;
    font-size: 12px;
    letter-spacing: 5px;
    margin-bottom: 14px;
}

.hero-title {
    color: #ffffff;
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(38px, 7vw, 68px);
    font-weight: 800;
    letter-spacing: 5px;
    text-shadow: 0 0 22px rgba(48, 183, 255, 0.55);
    margin: 0;
}

.hero-subtitle {
    color: #9bc9e9;
    font-size: 21px;
    letter-spacing: 2px;
    margin-top: 12px;
}

.hero-description {
    color: #b6cce0;
    font-size: 17px;
    max-width: 720px;
    margin: 18px auto 0 auto;
    line-height: 1.6;
}

.section-label {
    color: #42c8ff;
    font-family: 'Orbitron', sans-serif;
    font-size: 13px;
    letter-spacing: 3px;
    margin: 12px 0 18px 0;
}

.metric-card {
    background: linear-gradient(145deg, #102c4b, #08182c);
    border: 1px solid rgba(53, 174, 255, 0.35);
    border-radius: 15px;
    padding: 20px 12px;
    text-align: center;
    min-height: 112px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.18);
}

.metric-number {
    color: #42c8ff;
    font-family: 'Orbitron', sans-serif;
    font-size: 27px;
    font-weight: 700;
}

.metric-label {
    color: #a9c5dc;
    font-size: 15px;
    margin-top: 7px;
}

.panel {
    background: linear-gradient(145deg, rgba(15, 40, 68, 0.95), rgba(5, 19, 36, 0.96));
    border: 1px solid rgba(53, 174, 255, 0.30);
    border-radius: 17px;
    padding: 22px;
    margin: 12px 0 18px 0;
    box-shadow: 0 8px 24px rgba(0,0,0,0.18);
}

.panel-title {
    color: #42c8ff;
    font-family: 'Orbitron', sans-serif;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 15px;
}

.info-line {
    color: #e0efff;
    font-size: 17px;
    line-height: 1.8;
    border-bottom: 1px solid rgba(100, 170, 220, 0.10);
    padding: 5px 0;
}

.info-line b {
    color: #42c8ff;
}

.history-card {
    background: linear-gradient(120deg, #102c4b, #091a30);
    border-left: 4px solid #42c8ff;
    border-radius: 10px;
    padding: 17px;
    margin: 12px 0;
}

.history-heading {
    color: #42c8ff;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 8px;
}

.history-description {
    color: #d7e8f8;
    font-size: 16px;
    line-height: 1.7;
}

.player-card {
    background: linear-gradient(110deg, #102c4b, #0a1b30);
    border: 1px solid rgba(53, 174, 255, 0.25);
    border-radius: 11px;
    padding: 13px 16px;
    margin: 9px 0;
    color: #e8f5ff;
    font-size: 17px;
}

.result-name {
    font-family: 'Orbitron', sans-serif;
    color: #ffffff;
    font-size: 25px;
    font-weight: 700;
    text-shadow: 0 0 14px rgba(66, 200, 255, 0.3);
}

.upload-hint {
    color: #9fc5e2;
    font-size: 16px;
    text-align: center;
    padding: 5px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #102c4b, #08182c);
    border: 1px solid rgba(53, 174, 255, 0.35);
    border-radius: 14px;
    padding: 16px;
}

div[data-testid="stMetricValue"] {
    color: #42c8ff !important;
    font-family: 'Orbitron', sans-serif;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #168bff, #42e5ff);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #081a30;
    padding: 8px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    background: #102944;
    border-radius: 8px;
    color: #b9d8ef;
    padding: 10px 16px;
}

.stTabs [aria-selected="true"] {
    background: #12558a !important;
    color: white !important;
}

div[data-testid="stFileUploader"] {
    background: rgba(10, 34, 59, 0.75);
    border: 1px dashed #299ddd;
    border-radius: 14px;
    padding: 14px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

.stAlert {
    border-radius: 12px;
}

hr {
    border-color: rgba(66, 200, 255, 0.2);
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# CARGAR MODELO
# =====================================================

@st.cache_resource
def cargar_modelo():
    modelo = tf.keras.models.load_model(RUTA_MODELO)

    with open(RUTA_CLASES, "r", encoding="utf-8") as archivo:
        clases = json.load(archivo)

    clases_invertidas = {
        int(indice): nombre
        for nombre, indice in clases.items()
    }

    return modelo, clases_invertidas


# =====================================================
# CARGAR BASE DE DATOS
# =====================================================

@st.cache_data
def cargar_equipos():
    equipos = {}

    with open(RUTA_EQUIPOS, "r", encoding="utf-8-sig") as archivo:
        lector = csv.DictReader(archivo)

        for fila in lector:
            equipos[fila["clase"]] = fila

    return equipos


# =====================================================
# PREPARAR IMAGEN
# =====================================================

def preparar_imagen(imagen):
    imagen = imagen.convert("RGB")
    imagen = imagen.resize((224, 224))

    arreglo = np.array(imagen, dtype=np.float32)
    arreglo = preprocess_input(arreglo)
    arreglo = np.expand_dims(arreglo, axis=0)

    return arreglo


# =====================================================
# RECONOCIMIENTO CNN
# =====================================================

def reconocer(imagen, modelo, clases):
    entrada = preparar_imagen(imagen)

    predicciones = modelo.predict(entrada, verbose=0)[0]

    resultados = []

    for indice, probabilidad in enumerate(predicciones):
        clase = clases.get(indice)

        if clase:
            resultados.append({
                "clase": clase,
                "probabilidad": float(probabilidad)
            })

    resultados.sort(
        key=lambda x: x["probabilidad"],
        reverse=True
    )

    return resultados


# =====================================================
# OBTENER INFORMACIÓN
# =====================================================

def obtener_valor(equipo, campo):
    valor = equipo.get(campo, "")

    if valor is None:
        return "Información no disponible"

    valor = str(valor).strip()

    if valor == "" or valor.lower() in ["nan", "none"]:
        return "Información no disponible"

    return valor


# =====================================================
# INFORMACIÓN GENERAL
# =====================================================

def mostrar_informacion_general(equipo):
    st.markdown(
        '<div class="panel">'
        '<div class="panel-title">🌍 INFORMACIÓN GENERAL</div>',
        unsafe_allow_html=True
    )

    datos = [
        ("País", "pais"),
        ("Tipo de equipo", "tipo"),
        ("Continente", "continente"),
        ("Competición", "competicion"),
        ("Confederación", "confederacion"),
        ("Ciudad", "ciudad"),
        ("Año de fundación", "anio_fundacion"),
        ("Estadio", "estadio")
    ]

    for etiqueta, campo in datos:
        valor = obtener_valor(equipo, campo)

        st.markdown(
            f'<div class="info-line">'
            f'<b>{html.escape(etiqueta)}:</b> {html.escape(valor)}'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# HISTORIA
# =====================================================

def mostrar_historia(equipo):
    historia = obtener_valor(equipo, "historia")

    st.markdown(
        '<div class="panel">'
        '<div class="panel-title">📖 HISTORIA Y TRAYECTORIA</div>',
        unsafe_allow_html=True
    )

    if historia != "Información no disponible":
        partes = [
            parte.strip()
            for parte in historia.split("|")
            if parte.strip()
        ]

        for parte in partes:
            if ":" in parte:
                titulo, descripcion = parte.split(":", 1)

                st.markdown(
                    f'<div class="history-card">'
                    f'<div class="history-heading">'
                    f'◆ {html.escape(titulo.strip())}'
                    f'</div>'
                    f'<div class="history-description">'
                    f'{html.escape(descripcion.strip())}'
                    f'</div></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="history-card">'
                    f'<div class="history-description">'
                    f'{html.escape(parte)}'
                    f'</div></div>',
                    unsafe_allow_html=True
                )
    else:
        st.info("Todavía no hay una historia registrada.")

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# TÍTULOS
# =====================================================

def mostrar_titulos(equipo):
    titulos = obtener_valor(equipo, "titulos")

    st.markdown(
        '<div class="panel">'
        '<div class="panel-title">🏆 TÍTULOS Y PALMARÉS</div>',
        unsafe_allow_html=True
    )

    if titulos != "Información no disponible":
        lista_titulos = [
            titulo.strip()
            for titulo in titulos.split(";")
            if titulo.strip()
        ]

        for titulo in lista_titulos:
            if ":" in titulo:
                competicion, cantidad = titulo.split(":", 1)

                st.markdown(
                    f'<div class="player-card">'
                    f'<div style="color:#42c8ff;font-size:18px;'
                    f'font-weight:bold;margin-bottom:6px;">'
                    f'🏆 {html.escape(competicion.strip())}'
                    f'</div>'
                    f'<div>{html.escape(cantidad.strip())}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="player-card">'
                    f'🏆 {html.escape(titulo)}'
                    f'</div>',
                    unsafe_allow_html=True
                )
    else:
        st.info("No hay títulos registrados.")

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# JUGADORES
# =====================================================

def mostrar_jugadores(equipo):
    jugadores = obtener_valor(equipo, "jugadores_destacados")

    st.markdown(
        '<div class="panel">'
        '<div class="panel-title">⭐ JUGADORES DESTACADOS</div>',
        unsafe_allow_html=True
    )

    if jugadores != "Información no disponible":
        lista_jugadores = [
            jugador.strip()
            for jugador in jugadores.replace(";", ",").split(",")
            if jugador.strip()
        ]

        for jugador in lista_jugadores:
            st.markdown(
                f'<div class="player-card">'
                f'⚽ {html.escape(jugador)}'
                f'</div>',
                unsafe_allow_html=True
            )
    else:
        st.info("No hay jugadores registrados.")

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# INFORMACIÓN COMPLETA
# =====================================================

def mostrar_informacion(equipo):
    tab1, tab2, tab3, tab4 = st.tabs([
        "🌍 General",
        "📖 Historia",
        "🏆 Títulos",
        "⭐ Jugadores"
    ])

    with tab1:
        mostrar_informacion_general(equipo)

    with tab2:
        mostrar_historia(equipo)

    with tab3:
        mostrar_titulos(equipo)

    with tab4:
        mostrar_jugadores(equipo)


# =====================================================
# ENCABEZADO PRINCIPAL
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">NEXT GENERATION FOOTBALL TECHNOLOGY</div>
    <div class="hero-title">⚽ FOOTIX</div>
    <div class="hero-subtitle">FOOTBALL INTELLIGENCE SYSTEM</div>
    <div class="hero-description">
        La tecnología de inteligencia artificial aplicada al fútbol.
        Analiza escudos, identifica equipos y descubre su historia,
        estadísticas y legado deportivo.
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# CARGAR INFORMACIÓN
# =====================================================

try:
    modelo, clases = cargar_modelo()
    equipos = cargar_equipos()

except Exception as error:
    st.error(f"Error cargando el modelo o la base de datos: {error}")
    st.stop()


# =====================================================
# MÉTRICAS
# =====================================================

st.markdown(
    '<div class="section-label">▸ CENTRO DE INFORMACIÓN</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-number">{len(equipos)}</div>'
        f'<div class="metric-label">Equipos registrados</div>'
        f'</div>',
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-number">{len(clases)}</div>'
        f'<div class="metric-label">Clases del modelo</div>'
        f'</div>',
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        '<div class="metric-card">'
        '<div class="metric-number">CNN</div>'
        '<div class="metric-label">Tecnología MobileNetV2</div>'
        '</div>',
        unsafe_allow_html=True
    )

st.write("")
st.divider()


# =====================================================
# ZONA DE RECONOCIMIENTO
# =====================================================

st.markdown(
    '<div class="section-label">▸ SISTEMA DE RECONOCIMIENTO</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="panel">
    <div class="panel-title">⚡ ANALIZADOR INTELIGENTE DE ESCUDOS</div>
    <div class="upload-hint">
        Carga el escudo de un club o selección para que FOOTIX
        analice la imagen mediante su red neuronal convolucional.
        <br><br>
        Formatos compatibles: PNG · JPG · JPEG · WEBP
    </div>
</div>
""", unsafe_allow_html=True)

archivo = st.file_uploader(
    "Selecciona el escudo que deseas analizar",
    type=["png", "jpg", "jpeg", "webp"],
    help="Carga una imagen del escudo, no una bandera ni una fotografía del equipo."
)

if archivo is not None:
    try:
        imagen = Image.open(archivo).convert("RGB")

        col_imagen, col_resultado = st.columns([1, 2])

        with col_imagen:
            st.markdown("#### 🖼️ Imagen cargada")
            st.image(
                imagen,
                caption="Escudo recibido por FOOTIX",
                use_container_width=True
            )

        with col_resultado:
            with st.spinner("⚡ Analizando escudo con inteligencia artificial..."):
                resultados = reconocer(imagen, modelo, clases)

            if resultados:
                mejor = resultados[0]

                clase = mejor["clase"]
                probabilidad = mejor["probabilidad"]

                equipo = equipos.get(clase)

                st.markdown("#### 📊 RESULTADO DEL ANÁLISIS")

                st.metric(
                    "Confianza de la predicción",
                    f"{probabilidad * 100:.2f}%"
                )

                st.progress(min(probabilidad, 1.0))

                if equipo:
                    nombre = obtener_valor(equipo, "nombre")

                    st.markdown(
                        f'<div class="result-name">⚽ {html.escape(nombre)}</div>',
                        unsafe_allow_html=True
                    )

                    if probabilidad >= 0.80:
                        st.success("El modelo asigna una confianza alta a esta predicción.")
                    elif probabilidad >= 0.50:
                        st.info("Predicción principal del modelo. Conviene verificar el resultado.")
                    else:
                        st.warning("Confianza baja. El resultado puede ser incorrecto.")

                    st.write("")
                    st.markdown("### 📚 Perfil del equipo")
                    mostrar_informacion(equipo)

                else:
                    st.warning(
                        "No se encontró información del equipo en equipos.csv."
                    )

                # TOP 3
                st.divider()

                st.markdown(
                    '<div class="section-label">▸ PRINCIPALES PREDICCIONES</div>',
                    unsafe_allow_html=True
                )

                for posicion, resultado in enumerate(resultados[:3], start=1):
                    equipo_candidato = equipos.get(resultado["clase"], {})

                    nombre = equipo_candidato.get(
                        "nombre",
                        resultado["clase"]
                    )

                    porcentaje = resultado["probabilidad"] * 100

                    st.write(
                        f"**{posicion}. {nombre}** — {porcentaje:.2f}%"
                    )

                    st.progress(
                        min(resultado["probabilidad"], 1.0)
                    )

            else:
                st.warning("No se pudieron obtener predicciones.")

    except Exception as error:
        st.error(f"No se pudo procesar la imagen: {error}")


# =====================================================
# PIE DE PÁGINA
# =====================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:25px 10px;
    border-top:1px solid rgba(66,200,255,0.2);
">
    <div style="
        font-family:Orbitron,sans-serif;
        color:#42c8ff;
        font-size:22px;
        letter-spacing:4px;
    ">⚽ FOOTIX</div>
    <div style="color:#8eabc4;font-size:14px;margin-top:10px;">
        FOOTBALL INTELLIGENCE SYSTEM
    </div>
    <div style="color:#718da7;font-size:13px;margin-top:8px;">
        Proyecto académico de Ingeniería en Inteligencia Artificial
        <br>
        CNN · TensorFlow · MobileNetV2 · Streamlit
    </div>
    <div style="color:#617d98;font-size:12px;margin-top:12px;">
        Sistema experimental. Las probabilidades son salidas del modelo
        y no representan una precisión validada independientemente.
    </div>
</div>
""", unsafe_allow_html=True)
