import requests
import json
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer

print("Iniciando sistemas locales...")
cliente_qdrant = QdrantClient(url="http://localhost:6333")
coleccion = "literatura_phd"
modelo_vectores = SentenceTransformer('intfloat/multilingual-e5-small')

if not cliente_qdrant.collection_exists(collection_name=coleccion):
    cliente_qdrant.create_collection(
        collection_name=coleccion,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

def reconstruir_abstract(inverted_index):
    if not inverted_index:
        return ""
    palabras = {}
    for palabra, posiciones in inverted_index.items():
        for pos in posiciones:
            palabras[pos] = palabra
    return " ".join([palabras[i] for i in sorted(palabras.keys())])

def expandir_termino_scraping(concepto_base):
    print(f"Mapeando subcampos de la ciencia política para: '{concepto_base}'...")
    prompt = f"""Eres un director de investigación en Ciencia Política Contemporánea.
    Dado el tema: '{concepto_base}', genera una lista JSON con 5 consultas de búsqueda académica en inglés (de 3 a 5 palabras cada una) que cubran distintas ramas contemporáneas de la disciplina:
    1. Política Comparada e Instituciones (regímenes, democratización, sistemas electorales, estado).
    2. Relaciones Internacionales y Geopolítica (gobernanza global, seguridad, orden internacional).
    3. Economía Política Contemporánea (desarrollo, regulación, mercados, políticas públicas).
    4. Comportamiento Político y Sociedad (opinión pública, movimientos sociales, polarización).
    5. Teoría Política Contemporánea y Gobernanza (legitimidad, democracia deliberativa, tecnología).
    
    NO te limites a filosofía clásica del siglo XIX. Enfócate en investigación politológica moderna y empírica/teórica actual.
    Devuelve SOLO un objeto JSON con la clave "queries": ["q1", "q2", "q3", "q4", "q5"]."""
    
    resp = ollama.chat(model='hermes3:8b', messages=[{'role': 'user', 'content': prompt}], format='json')
    try:
        return json.loads(resp['message']['content']).get("queries", [concepto_base])
    except:
        return [concepto_base]

# --- CONFIGURACIÓN DE SCRAPING AMPLIO ---
concepto_inicial = "contemporary political science"
consultas_expandidas = expandir_termino_scraping(concepto_inicial)
print(f"Sub-consultas generadas por Hermes: {consultas_expandidas}")

papers_por_consulta = 4 # Sube este número (ej. 25 o 50) para construir el corpus masivo
puntos_a_guardar = []

for query in consultas_expandidas:
    print(f"\n--- Extrayendo en OpenAlex: '{query}' ---")
    url = f"https://api.openalex.org/works?search={query}&per-page={papers_por_consulta}"
    resultados = requests.get(url).json().get("results", [])

    for idx, paper in enumerate(resultados, start=1):
        titulo = paper.get("title", "Sin título")
        doi = paper.get("doi") or f"no-doi-{abs(hash(titulo))}"
        anio = paper.get("publication_year", 0)
        abstract = reconstruir_abstract(paper.get("abstract_inverted_index"))
        
        if not abstract:
            continue
            
        print(f"  Clasificando con Hermes: {titulo[:45]}...")
        
        prompt_analisis = f"""Analiza este abstract de investigación académica.
        Devuelve un JSON estricto con estas claves:
        "subdisciplina": (ej. Política Comparada, Relaciones Internacionales, Economía Política, Políticas Públicas, Teoría Política, Derecho Público),
        "conceptos_clave": [lista de 3 a 5 variables, instituciones o fenómenos políticos estudiados],
        "enfoque_metodologico": (ej. cuantitativo, cualitativo, estudio de caso, formal/teórico, comparado),
        "tesis_central": "síntesis precisa en 1 frase en español".
        
        Abstract: {abstract}"""
        
        resp_llm = ollama.chat(model='hermes3:8b', messages=[{'role': 'user', 'content': prompt_analisis}], format='json')
        
        try:
            analisis = json.loads(resp_llm['message']['content'])
        except:
            analisis = {"subdisciplina": "General", "conceptos_clave": [], "enfoque_metodologico": "N/A", "tesis_central": ""}

        # Vectorizamos combinando título, subdisciplina, conceptos clave y abstract
        nodos = ", ".join(analisis.get("conceptos_clave", []))
        subdisc = analisis.get("subdisciplina", "")
        texto_enriquecido = f"passage: {titulo}. Subdisciplina: {subdisc}. Conceptos: {nodos}. {abstract}"
        
        vector = modelo_vectores.encode(texto_enriquecido).tolist()
        id_unico = abs(hash(doi)) % (10 ** 9)
        
        puntos_a_guardar.append(
            PointStruct(
                id=id_unico, 
                vector=vector, 
                payload={
                    "titulo": titulo,
                    "doi": doi,
                    "anio": anio,
                    "query_origen": query,
                    "abstract": abstract,
                    "analisis_ia": analisis
                }
            )
        )

if puntos_a_guardar:
    cliente_qdrant.upsert(collection_name=coleccion, points=puntos_a_guardar)
    print(f"\n¡Éxito! {len(puntos_a_guardar)} registros de ciencia política contemporánea guardados en Qdrant.")
