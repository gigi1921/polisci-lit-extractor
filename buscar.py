import ollama
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

cliente_qdrant = QdrantClient(url="http://localhost:6333")
modelo_vectores = SentenceTransformer('intfloat/multilingual-e5-small')

def expandir_consulta_contemporanea(consulta_usuario):
    prompt = f"""Actúa como un politólogo experto en todo el espectro de la Ciencia Política Contemporánea.
    El investigador busca: '{consulta_usuario}'.
    Expande este término hacia una red semántica amplia que conecte con:
    1. Instituciones políticas, regímenes, diseño constitucional y gobernanza.
    2. Actores políticos, partidos, movimientos sociales, élites y comportamiento electoral.
    3. Economía política, políticas públicas, estado de bienestar, regulación y desarrollo.
    4. Relaciones internacionales, seguridad, diplomacia, organizaciones multilaterales y geopolítica.
    
    Redacta un párrafo denso de 70 palabras (mitad en español, mitad en inglés) que articule estas dimensiones analíticas y empíricas contemporáneas sin usar listas ni limitarse a autores antiguos."""
    
    resp = ollama.chat(model='hermes3:8b', messages=[{'role': 'user', 'content': prompt}])
    return resp['message']['content']

consulta = "ciencia política"
print(f"Consulta original: '{consulta}'")
print("Hermes está expandiendo el espectro politológico...")

red_semantica = expandir_consulta_contemporanea(consulta)
print(f"\n[Espectro Semántico Generado]:\n{red_semantica}\n" + "="*60)

vector_expandido = modelo_vectores.encode(f"query: {consulta}. {red_semantica}").tolist()

resultados = cliente_qdrant.query_points(
    collection_name="literatura_phd",
    query=vector_expandido,
    limit=5
).points

for r in resultados:
    datos = r.payload
    if not datos.get("titulo"):
        continue
    ia = datos.get("analisis_ia", {})
    print(f"Título: {datos.get('titulo')} ({datos.get('anio')})")
    print(f"DOI: {datos.get('doi')}")
    print(f"Subdisciplina: {ia.get('subdisciplina', 'N/A')} | Enfoque: {ia.get('enfoque_metodologico', 'N/A')}")
    print(f"Conceptos clave: {', '.join(ia.get('conceptos_clave', []))}")
    print(f"Tesis: {ia.get('tesis_central')}")
    print(f"Afinidad semántica: {r.score:.4f}\n" + "-"*40)
