import re
import time
import urllib.parse
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from utils_dedup import normalizar_doi, generar_id_canonico, cargar_estado_seguro, guardar_estado_atomico

# --- CONFIGURACIÓN CROSSREF ---
ARCHIVO_ESTADO = "estado_crossref.json"
COLECCION = "literatura_phd"
TAMANO_PAGINA = 100
PAUSA_SEGUNDOS = 0.5
CORREO_POLITE_POOL = "juan.rueda1411@gmail.com"

EJES_CROSSREF = [
    "comparative politics state institutions",
    "international relations security diplomacy",
    "political economy development welfare",
    "public policy regulation governance",
    "constitutional law democracy elections",
    "political theory sovereignty legitimacy"
]

print("Iniciando Cosechador 4 [Crossref] con deduplicación SHA-256...")
cliente_qdrant = QdrantClient(url="http://localhost:6333")
modelo_vectores = SentenceTransformer('intfloat/multilingual-e5-small')

estado = cargar_estado_seguro(ARCHIVO_ESTADO, {"eje_index": 0, "cursor": "*", "total_procesados": 0})
headers = {"User-Agent": f"PolisciLitExtractor/1.0 (mailto:{CORREO_POLITE_POOL})"}

print(f"Estado Crossref cargado: {estado['total_procesados']:,} procesados | Eje #{estado['eje_index'] + 1}")

def limpiar_html_jats(texto):
    """Crossref suele devolver abstracts con etiquetas XML/JATS (<jats:p>). Esta función las limpia."""
    if not texto:
        return ""
    limpio = re.sub(r'<[^>]+>', ' ', texto)
    return " ".join(limpio.split())

try:
    while estado["eje_index"] < len(EJES_CROSSREF):
        eje = EJES_CROSSREF[estado["eje_index"]]
        print(f"\n=== [Crossref] EJE [{estado['eje_index'] + 1}/{len(EJES_CROSSREF)}]: '{eje}' ===")

        while estado["cursor"]:
            cursor_encoded = urllib.parse.quote(estado["cursor"])
            query_encoded = urllib.parse.quote(eje)
            url = (
                f"https://api.crossref.org/works?"
                f"query={query_encoded}&filter=has-abstract:true"
                f"&rows={TAMANO_PAGINA}&cursor={cursor_encoded}"
            )

            try:
                resp = requests.get(url, headers=headers, timeout=25)
            except requests.exceptions.RequestException as e:
                print(f"  [Crossref Red] {e}. Reposando 15s...")
                time.sleep(15)
                continue

            if resp.status_code == 429:
                print("  [Crossref 429] Reposando 30s...")
                time.sleep(30)
                continue
            elif resp.status_code != 200:
                print(f"  [Crossref HTTP {resp.status_code}] Saltando eje...")
                break

            mensaje = resp.json().get("message", {})
            items = mensaje.get("items", [])
            siguiente_cursor = mensaje.get("next-cursor")

            if not items:
                break

            textos, metadatos, ids = [], [], []
            ids_vistos = set()

            for item in items:
                abstract = limpiar_html_jats(item.get("abstract", ""))
                if len(abstract) < 80:
                    continue

                titulos = item.get("title") or ["Sin título"]
                titulo = " ".join(titulos[0].split()) if titulos else "Sin título"
                doi_canonico = normalizar_doi(item.get("DOI"))
                if not doi_canonico:
                    continue

                tipo_obra = item.get("type", "journal-article")
                citas = item.get("is-referenced-by-count") or 0
                conceptos = item.get("subject") or ["Political Science"]

                # Extraer año de publicación de Crossref
                anio = 0
                for campo_fecha in ["published-print", "published-online", "created"]:
                    partes = item.get(campo_fecha, {}).get("date-parts", [[0]])
                    if partes and partes[0] and partes[0][0]:
                        anio = int(partes[0][0])
                        break

                id_unico = generar_id_canonico(doi_canonico, f"cr:{doi_canonico}")
                if id_unico in ids_vistos:
                    continue
                ids_vistos.add(id_unico)

                textos.append(f"passage: [{tipo_obra}] {titulo}. Temas: {', '.join(conceptos[:5])}. {abstract}")
                ids.append(id_unico)
                metadatos.append({
                    "titulo": titulo,
                    "doi": doi_canonico,
                    "fuente": "crossref",
                    "tipo": tipo_obra,
                    "anio": anio,
                    "citas": citas,
                    "conceptos": conceptos[:6],
                    "eje_origen": eje,
                    "abstract": abstract,
                    "enriquecido_hermes": False
                })

            if textos:
                vectores = modelo_vectores.encode(textos, batch_size=64, show_progress_bar=False).tolist()
                puntos = [PointStruct(id=ids[i], vector=vectores[i], payload=metadatos[i]) for i in range(len(textos))]
                cliente_qdrant.upsert(collection_name=COLECCION, points=puntos)
                estado["total_procesados"] += len(puntos)

            estado["cursor"] = siguiente_cursor
            guardar_estado_atomico(ARCHIVO_ESTADO, estado)
            print(f"  [Checkpoint Crossref] Procesados: {estado['total_procesados']:,} | Último tipo: {metadatos[-1]['tipo'] if metadatos else 'N/A'}")
            time.sleep(PAUSA_SEGUNDOS)

        estado["eje_index"] += 1
        estado["cursor"] = "*"
        guardar_estado_atomico(ARCHIVO_ESTADO, estado)

except KeyboardInterrupt:
    guardar_estado_atomico(ARCHIVO_ESTADO, estado)
    print(f"\n[Crossref Pausado] Checkpoint atómico guardado en '{ARCHIVO_ESTADO}'.")