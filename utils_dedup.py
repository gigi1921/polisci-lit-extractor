import os
import re
import json
import hashlib

def normalizar_doi(doi_raw):
    """Extrae y normaliza el DOI puro (ej. '10.1017/s0003055420000123')."""
    if not doi_raw or not isinstance(doi_raw, str):
        return None
    doi_limpio = doi_raw.strip().lower()
    # Elimina prefijos de URL comunes (https://doi.org/, http://dx.doi.org/, doi:)
    doi_limpio = re.sub(r'^(https?://(dx\.)?doi\.org/|doi:\s*)', '', doi_limpio)
    # Verifica que tenga el formato estándar de DOI (empieza por 10.)
    if doi_limpio.startswith("10.") and "/" in doi_limpio:
        return doi_limpio
    return None

def generar_id_canonico(doi_raw, fallback_id):
    """
    Genera un entero de 63 bits determinista usando SHA-256.
    Si existe un DOI válido, OpenAlex, Semantic Scholar y Crossref generarán
    EXACTAMENTE el mismo ID numérico, evitando duplicados en Qdrant.
    """
    doi_canonico = normalizar_doi(doi_raw)
    clave_unica = f"doi:{doi_canonico}" if doi_canonico else f"fallback:{fallback_id.strip().lower()}"
    digest = hashlib.sha256(clave_unica.encode("utf-8")).hexdigest()
    # Convierte los primeros 15 caracteres hexadecimales a entero positivo de 60 bits (compatible con Qdrant uint64)
    return int(digest[:15], 16)

def cargar_estado_seguro(ruta_archivo, estado_inicial):
    if os.path.exists(ruta_archivo):
        try:
            with open(ruta_archivo, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"[Alerta] '{ruta_archivo}' dañado. Iniciando desde respaldo limpio.")
    return estado_inicial

def guardar_estado_atomico(ruta_archivo, estado):
    """Escritura atómica para evitar corrupción de JSON si se corta la luz o se pulsa Ctrl+C."""
    ruta_tmp = f"{ruta_archivo}.tmp"
    with open(ruta_tmp, "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=2, ensure_ascii=False)
    os.replace(ruta_tmp, ruta_archivo)