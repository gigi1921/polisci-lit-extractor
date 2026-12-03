import time
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from utils_dedup import normalizar_doi, generar_id_canonico, cargar_estado_seguro, guardar_estado_atomico

# --- CONFIGURACIÓN SEMANTIC SCHOLAR ---
ARCHIVO_ESTADO = "estado_s2.json"
COLECCION = "literatura_phd"
PAUSA_SEGUNDOS = 3.2  # Cumple estrictamente límite gratuito sin clave (100 req / 5 min)

EJES = [
    "political science",
    "comparative politics",
    "international relations",
    "political economy",
    "public policy",
    "political theory",
    "electoral systems",
    "global governance",
    "constitutional law",
    "welfare state"
]

print("Iniciando Cosechador 2 [Semantic Scholar] con deduplicación SHA-256...")
cliente_qdrant = QdrantClient(url="http://localhost:6333")
modelo_vectores = SentenceTransformer('intfloat/multilingual-e5-small')

estado = cargar_estado_seguro(ARCHIVO_ESTADO, {"eje_index": 0, "offset": 0, "total_procesados": 0})
print(f"Estado S2 cargado: {estado['total_procesados']:,} procesados | Eje #{estado['eje_index'] + 1}")

try:
    while estado["eje_index"] < len(EJES):
        eje = EJES[estado["eje_index"]]
        print(f"\n=== [Semantic Scholar] EJE [{estado['eje_index'] + 1}/{len(EJES)}]: '{eje}' (offset {estado['offset']}) ===")

        while estado["offset"] < 9900:
            url = (
                f"https://api.semanticscholar.org/graph/v1/paper/search?"
                f"query={eje}&offset={estado['offset']}&limit=100"
                f"&fields=title,abstract,year,citationCount,externalIds,fieldsOfStudy"
            )
            
            try:
                resp = requests.get(url, timeout=20)
            except requests.exceptions.RequestException as e:
                print(f"  [S2 Red] {e}. Reposando 15s...")
                time.sleep(15)
                continue

            if resp.status_code == 429:
                print("  [S2 Límite 429] Reposando 60s...")
                time.sleep(60)
                continue
            elif resp.status_code != 200:
                print(f"  [S2 HTTP {resp.status_code}] Saltando eje...")
                break

            datos = resp.json().get("data", [])
            if not datos:
                break

            textos, metadatos, ids = [], [], []
            ids_vistos_en_lote = set()

            for item in datos:
                abstract = item.get("abstract") or ""
                if len(abstract) < 80:
                    continue

                titulo = item.get("title") or "Sin título"
                s2_id = item.get("paperId", "")
                ext_ids = item.get("externalIds") or {}
                doi_canonico = normalizar_doi(ext_ids.get("DOI"))
                anio = item.get("year") or 0
                citas = item.get("citationCount") or 0
                conceptos = item.get("fieldsOfStudy") or ["Political Science"]

                id_unico = generar_id_canonico(doi_canonico, f"s2:{s2_id}")
                if id_unico in ids_vistos_en_lote:
                    continue
                ids_vistos_en_lote.add(id_unico)

                textos.append(f"passage: [article] {titulo}. Temas: {', '.join(conceptos)}. {abstract}")
                ids.append(id_unico)
                metadatos.append({
                    "titulo": titulo,
                    "doi": doi_canonico or f"s2:{s2_id}",
                    "fuente": "semantic_scholar",
                    "tipo": "article",
                    "anio": anio,
                    "citas": citas,
                    "conceptos": conceptos,
                    "eje_origen": eje,
                    "abstract": abstract,
                    "enriquecido_hermes": False
                })

            if textos:
                vectores = modelo_vectores.encode(textos, batch_size=64, show_progress_bar=False).tolist()
                puntos = [PointStruct(id=ids[i], vector=vectores[i], payload=metadatos[i]) for i in range(len(textos))]
                cliente_qdrant.upsert(collection_name=COLECCION, points=puntos)
                estado["total_procesados"] += len(puntos)

            estado["offset"] += 100
            guardar_estado_atomico(ARCHIVO_ESTADO, estado)
            print(f"  [Checkpoint S2] Procesados: {estado['total_procesados']:,} | Offset: {estado['offset']}")
            time.sleep(PAUSA_SEGUNDOS)

        estado["eje_index"] += 1
        estado["offset"] = 0
        guardar_estado_atomico(ARCHIVO_ESTADO, estado)

except KeyboardInterrupt:
    guardar_estado_atomico(ARCHIVO_ESTADO, estado)
    print(f"\n[S2 Pausado] Checkpoint atómico guardado en '{ARCHIVO_ESTADO}'.")