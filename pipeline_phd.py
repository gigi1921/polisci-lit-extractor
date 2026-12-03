import os
import json
import time
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer

# --- CONFIGURACIÓN GENERAL ---
META_GLOBAL = 3_000_000          # Límite máximo total de registros
ARCHIVO_ESTADO = "estado_scraping.json"
COLECCION = "literatura_phd"
TAMANO_PAGINA = 200              # Máximo permitido por OpenAlex
LOTE_QDRANT = 100                # Autoguardado en Qdrant cada 100 registros
PAUSA_ENTRE_PAGINAS = 0.25       # Reposo preventivo (4 req/seg, seguro para Polite Pool)
CORREO_POLITE_POOL = "juan.rueda1411@gmail.com"

# Amplio espectro de Ciencia Política, Economía Política, Derecho, Historia y Datasets
EJES_TEMATICOS = [
    "political science",
    "comparative politics",
    "international relations",
    "political economy",
    "public policy governance",
    "political theory philosophy",
    "constitutional law state",
    "electoral systems democratization",
    "security conflict diplomacy",
    "social movements political behavior",
    "welfare state development economics",
    "global governance multilateralism"
]

# Incluye artículos, libros, capítulos de libros, datasets y working papers
FILTRO_OPENALEX = "has_abstract:true,type:article|book|book-chapter|dataset|preprint"

print("Iniciando motores de extracción masiva (Etapa 1: Cosecha y Vectorización)...")
cliente_qdrant = QdrantClient(url="http://localhost:6333")
modelo_vectores = SentenceTransformer('intfloat/multilingual-e5-small', device='cuda')

if not cliente_qdrant.collection_exists(collection_name=COLECCION):
    cliente_qdrant.create_collection(
        collection_name=COLECCION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

def cargar_estado():
    if os.path.exists(ARCHIVO_ESTADO):
        with open(ARCHIVO_ESTADO, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "eje_index": 0,
        "cursor": "*",
        "total_indexados": 0
    }

def guardar_estado(estado):
    with open(ARCHIVO_ESTADO, "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=2)

def reconstruir_abstract(inverted_index):
    if not inverted_index:
        return ""
    palabras = {}
    for palabra, posiciones in inverted_index.items():
        for pos in posiciones:
            palabras[pos] = palabra
    return " ".join([palabras[i] for i in sorted(palabras.keys())])

def peticion_con_reposo(url, headers):
    espera = 2
    while True:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                print(f"  [Límite de velocidad 429] Reposando {espera}s antes de reintentar...")
                time.sleep(espera)
                espera = min(espera * 2, 120) # Backoff exponencial hasta 2 minutos
            elif resp.status_code >= 500:
                print(f"  [Error servidor OpenAlex {resp.status_code}] Reposando 10s...")
                time.sleep(10)
            else:
                print(f"  [Aviso HTTP {resp.status_code}] Saltando bloque...")
                return None
        except requests.exceptions.RequestException as e:
            print(f"  [Error de red] {e}. Reposando 15s...")
            time.sleep(15)

# --- EJECUCIÓN CONTINUA CON CHECKPOINTS ---
estado = cargar_estado()
headers = {"User-Agent": f"mailto:{CORREO_POLITE_POOL}"}

print(f"Estado cargado: {estado['total_indexados']:,} registros previos | Eje #{estado['eje_index'] + 1}")

try:
    while estado["eje_index"] < len(EJES_TEMATICOS) and estado["total_indexados"] < META_GLOBAL:
        eje_actual = EJES_TEMATICOS[estado["eje_index"]]
        print(f"\n==========================================")
        print(f"ETAPA 1 - EJE [{estado['eje_index'] + 1}/{len(EJES_TEMATICOS)}]: '{eje_actual}'")
        print(f"==========================================")

        while estado["cursor"] and estado["total_indexados"] < META_GLOBAL:
            url = (
                f"https://api.openalex.org/works?"
                f"search={eje_actual}&filter={FILTRO_OPENALEX}"
                f"&per-page={TAMANO_PAGINA}&cursor={estado['cursor']}"
            )

            datos = peticion_con_reposo(url, headers)
            if not datos:
                break

            resultados = datos.get("results", [])
            siguiente_cursor = datos.get("meta", {}).get("next_cursor")

            if not resultados:
                print(f"Fin de resultados disponibles para '{eje_actual}'.")
                break

            textos_batch = []
            metadatos_batch = []
            ids_batch = []

            for paper in resultados:
                titulo = paper.get("title") or "Sin título"
                openalex_id = paper.get("id", "")
                doi = paper.get("doi") or openalex_id
                tipo_obra = paper.get("type", "unknown") # article, book, dataset, etc.
                anio = paper.get("publication_year") or 0
                citas = paper.get("cited_by_count") or 0
                idioma = paper.get("language") or "unknown"
                
                # Extraemos los conceptos oficiales ya etiquetados por OpenAlex
                conceptos = [c.get("display_name") for c in paper.get("concepts", [])[:6] if c.get("display_name")]
                abstract = reconstruir_abstract(paper.get("abstract_inverted_index"))

                if len(abstract) < 80:
                    continue

                texto_vector = f"passage: [{tipo_obra}] {titulo}. Temas: {', '.join(conceptos)}. {abstract}"
                textos_batch.append(texto_vector)
                
                # ID numérico determinista basado en el ID único de OpenAlex
                id_unico = abs(hash(openalex_id)) % (10 ** 12)
                ids_batch.append(id_unico)
                
                metadatos_batch.append({
                    "titulo": titulo,
                    "doi": doi,
                    "openalex_id": openalex_id,
                    "tipo": tipo_obra,
                    "anio": anio,
                    "citas": citas,
                    "idioma": idioma,
                    "conceptos": conceptos,
                    "eje_origen": eje_actual,
                    "abstract": abstract,
                    "enriquecido_hermes": False
                })

            # Vectorización masiva en GPU por lotes (ultra rápida)
            if textos_batch:
                vectores = modelo_vectores.encode(textos_batch, batch_size=64, show_progress_bar=False).tolist()
                puntos = [
                    PointStruct(id=ids_batch[i], vector=vectores[i], payload=metadatos_batch[i])
                    for i in range(len(textos_batch))
                ]
                
                # Autoguardado en Qdrant
                cliente_qdrant.upsert(collection_name=COLECCION, points=puntos)
                estado["total_indexados"] += len(puntos)

            # Actualizamos el cursor y guardamos el checkpoint en disco
            estado["cursor"] = siguiente_cursor
            guardar_estado(estado)

            print(f"  [Checkpoint] Total en Qdrant: {estado['total_indexados']:,} / {META_GLOBAL:,} | Último tipo: {metadatos_batch[-1]['tipo'] if metadatos_batch else 'N/A'}")
            
            # Reposo preventivo para evitar saturar la red o el servidor
            time.sleep(PAUSA_ENTRE_PAGINAS)

        # Pasamos al siguiente eje temático y reiniciamos el cursor
        estado["eje_index"] += 1
        estado["cursor"] = "*"
        guardar_estado(estado)

except KeyboardInterrupt:
    print("\n[Pausa manual detectada] Guardando checkpoint exacto antes de salir...")
    guardar_estado(estado)
    print(f"Progreso asegurado en '{ARCHIVO_ESTADO}'. Total guardado: {estado['total_indexados']:,}.")

print("\nProceso detenido o completado.")