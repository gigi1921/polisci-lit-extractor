import json
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

cliente_qdrant = QdrantClient(url="http://localhost:6333")
COLECCION = "literatura_phd"
LOTE_PROCESAMIENTO = 50 # Procesa en bloques de 50 registros

print("Iniciando Etapa 2: Enriquecimiento conceptual con Hermes 3...")

while True:
    # Busca registros que aún no hayan sido analizados por Hermes
    registros, _ = cliente_qdrant.scroll(
        collection_name=COLECCION,
        scroll_filter=Filter(
            must=[FieldCondition(key="enriquecido_hermes", match=MatchValue(value=False))]
        ),
        limit=LOTE_PROCESAMIENTO,
        with_payload=True,
        with_vectors=False
    )

    if not registros:
        print("Todos los registros actuales ya están enriquecidos por Hermes.")
        break

    for punto in registros:
        datos = punto.payload
        abstract = datos.get("abstract", "")
        titulo = datos.get("titulo", "")

        prompt = f"""Analiza este registro académico ({datos.get('tipo', 'obra')}).
        Devuelve un JSON estricto con estas claves:
        "subdisciplina": (ej. Política Comparada, Relaciones Internacionales, Economía Política, Políticas Públicas, Teoría Política, Derecho),
        "enfoque_metodologico": (ej. cuantitativo, cualitativo, estudio de caso, formal/teórico, comparado, dataset),
        "tesis_central": "síntesis precisa en 1 frase en español".
        
        Título: {titulo}
        Abstract: {abstract}"""

        try:
            resp = ollama.chat(model='hermes3:8b', messages=[{'role': 'user', 'content': prompt}], format='json')
            analisis = json.loads(resp['message']['content'])
        except Exception:
            analisis = {"subdisciplina": "General", "enfoque_metodologico": "N/A", "tesis_central": ""}

        # Actualiza únicamente los metadatos en Qdrant sin tocar el vector
        cliente_qdrant.set_payload(
            collection_name=COLECCION,
            payload={
                "analisis_ia": analisis,
                "enriquecido_hermes": True
            },
            points=[punto.id]
        )
        print(f"  [Hermes OK] ({datos.get('tipo')}) {titulo[:50]}...")