import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from utils_dedup import normalizar_doi, generar_id_canonico, cargar_estado_seguro, guardar_estado_atomico

# --- CONFIGURACIÓN ARXIV ---
ARCHIVO_ESTADO = "estado_arxiv.json"
COLECCION = "literatura_phd"
TAMANO_PAGINA = 100
PAUSA_SEGUNDOS = 3.2  # Política oficial de arXiv: 1 req cada 3 segundos

# Categorías y consultas relevantes en arXiv (Economía, Física Social, CS/IA y Ciencia Política)
CONSULTAS_ARXIV = [
    'cat:econ.GN AND (political OR policy OR governance OR state)',
    'cat:econ.TH AND (voting OR election OR game OR institution)',
    'cat:physics.soc-ph AND (political OR polarization OR election OR democracy)',
    'cat:cs.CY AND (governance OR regulation OR democracy OR policy)',
    'all:"political economy" OR all:"comparative politics" OR all:"international relations"'
]

print("Iniciando Cosechador 3 [arXiv] con deduplicación SHA-256...")
cliente_qdrant = QdrantClient(url="http://localhost:6333")
modelo_vectores = SentenceTransformer('intfloat/multilingual-e5-small')

estado = cargar_estado_seguro(ARCHIVO_ESTADO, {"query_index": 0, "start": 0, "total_procesados": 0})
print(f"Estado arXiv cargado: {estado['total_procesados']:,} procesados | Consulta #{estado['query_index'] + 1}")

ns = {'atom': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}

try:
    while estado["query_index"] < len(CONSULTAS_ARXIV):
        query_raw = CONSULTAS_ARXIV[estado["query_index"]]
        query_encoded = urllib.parse.quote(query_raw)
        print(f"\n=== [arXiv] CONSULTA [{estado['query_index'] + 1}/{len(CONSULTAS_ARXIV)}] (start {estado['start']}) ===")

        # arXiv permite paginar profundamente por bloques de 100
        while estado["start"] < 30000:
            url = (
                f"http://export.arxiv.org/api/query?"
                f"search_query={query_encoded}&start={estado['start']}&max_results={TAMANO_PAGINA}"
                f"&sortBy=submittedDate&sortOrder=descending"
            )

            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PolisciLitExtractor/1.0 (mailto:juan.rueda1411@gmail.com)"})
                with urllib.request.urlopen(req, timeout=25) as response:
                    xml_data = response.read()
            except Exception as e:
                print(f"  [arXiv Red/HTTP] {e}. Reposando 15s...")
                time.sleep(15)
                continue

            root = ET.fromstring(xml_data)
            entries = root.findall('atom:entry', ns)

            if not entries:
                print("Fin de resultados disponibles para esta consulta en arXiv.")
                break

            textos, metadatos, ids = [], [], []
            ids_vistos = set()

            for entry in entries:
                titulo_el = entry.find('atom:title', ns)
                summary_el = entry.find('atom:summary', ns)
                id_el = entry.find('atom:id', ns)
                published_el = entry.find('atom:published', ns)
                doi_el = entry.find('arxiv:doi', ns)

                titulo = " ".join(titulo_el.text.split()) if titulo_el is not None and titulo_el.text else "Sin título"
                abstract = " ".join(summary_el.text.split()) if summary_el is not None and summary_el.text else ""
                arxiv_url = id_el.text.strip() if id_el is not None and id_el.text else ""
                arxiv_id = arxiv_url.split('/abs/')[-1]

                if len(abstract) < 80:
                    continue

                anio = int(published_el.text[:4]) if published_el is not None and published_el.text else 0
                doi_canonico = normalizar_doi(doi_el.text) if doi_el is not None else None
                categorias = [c.attrib.get('term') for c in entry.findall('atom:category', ns) if c.attrib.get('term')]

                id_unico = generar_id_canonico(doi_canonico, f"arxiv:{arxiv_id}")
                if id_unico in ids_vistos:
                    continue
                ids_vistos.add(id_unico)

                textos.append(f"passage: [preprint] {titulo}. Temas: {', '.join(categorias)}. {abstract}")
                ids.append(id_unico)
                metadatos.append({
                    "titulo": titulo,
                    "doi": doi_canonico or f"arxiv:{arxiv_id}",
                    "fuente": "arxiv",
                    "tipo": "preprint",
                    "anio": anio,
                    "citas": 0,
                    "conceptos": categorias,
                    "eje_origen": query_raw,
                    "abstract": abstract,
                    "enriquecido_hermes": False
                })

            if textos:
                vectores = modelo_vectores.encode(textos, batch_size=64, show_progress_bar=False).tolist()
                puntos = [PointStruct(id=ids[i], vector=vectores[i], payload=metadatos[i]) for i in range(len(textos))]
                cliente_qdrant.upsert(collection_name=COLECCION, points=puntos)
                estado["total_procesados"] += len(puntos)

            estado["start"] += TAMANO_PAGINA
            guardar_estado_atomico(ARCHIVO_ESTADO, estado)
            print(f"  [Checkpoint arXiv] Procesados: {estado['total_procesados']:,} | Offset: {estado['start']}")
            time.sleep(PAUSA_SEGUNDOS)

        estado["query_index"] += 1
        estado["start"] = 0
        guardar_estado_atomico(ARCHIVO_ESTADO, estado)

except KeyboardInterrupt:
    guardar_estado_atomico(ARCHIVO_ESTADO, estado)
    print(f"\n[arXiv Pausado] Checkpoint atómico guardado en '{ARCHIVO_ESTADO}'.")