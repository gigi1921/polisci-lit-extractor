from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer

print("1. Conectando a la base de datos Qdrant local...")
cliente_qdrant = QdrantClient(url="http://localhost:6333")

nombre_coleccion = "literatura_phd"

# Crea el espacio en la base de datos si no existe (pidiendo 384 dimensiones)
if not cliente_qdrant.collection_exists(collection_name=nombre_coleccion):
    cliente_qdrant.create_collection(
        collection_name=nombre_coleccion,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

print("2. Cargando modelo multilingüe...")
modelo = SentenceTransformer('intfloat/multilingual-e5-small')

print("3. Procesando documento de prueba...")
# Simulamos un abstract que descargaste de OpenAlex
texto = "Este paper analiza la transición económica de Singapur entre 1965 y 1990 bajo el modelo de estado desarrollista."

# Metadatos estructurados (lo que más adelante generará Hermes)
metadatos = {
    "autor": "Lee", 
    "año": 2021, 
    "tema": "Economía Política",
    "texto_original": texto
}

# Convertimos el texto en matemáticas
vector = modelo.encode(texto).tolist()

print("4. Guardando en la base de datos vectorial...")
cliente_qdrant.upsert(
    collection_name=nombre_coleccion,
    points=[
        PointStruct(
            id=1, # Un ID único para este documento
            vector=vector,
            payload=metadatos
        )
    ]
)
print("¡Éxito! Tu primer documento está indexado en Qdrant.")