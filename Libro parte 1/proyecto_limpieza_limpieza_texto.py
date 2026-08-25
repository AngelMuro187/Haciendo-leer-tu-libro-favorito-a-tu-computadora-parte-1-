import re
import spacy

def cargar_texto(ruta_archivo):
    """Carga el texto de entrada desde un archivo .txt."""
    with open(ruta_archivo, 'r', encoding='utf-8') as f:
        return f.read()

def limpiar_y_lematizar(texto):
    """
    Aplica el flujo completo de Procesamiento de Lenguaje Natural (PLN):
    1. Normalización a minúsculas
    2. Limpieza de caracteres especiales y números mediante expresiones regulares
    3. Tokenización, eliminación de stop words y lematización mediante spaCy
    """
    # 1. Normalización: convertir a minúsculas
    texto = texto.lower()
    
    # 2. Limpieza de caracteres: conservar únicamente letras en español y espacios
    texto = re.sub(r'[^a-záéíóúñ\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    # 3. Cargar el modelo en español de spaCy
    try:
        nlp = spacy.load("es_core_news_sm")
    except OSError:
        raise OSError("El modelo 'es_core_news_sm' no está instalado. Ejecuta: python -m spacy download es_core_news_sm")
    
    nlp.max_length = max(len(texto) + 1000, 1000000)
    
    # Procesar texto con el pipeline de spaCy
    doc = nlp(texto)
    
    # 4. Lematización y filtrado de Stop Words / Puntuación
    tokens_procesados = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and len(token.text) > 1
    ]
    
    return " ".join(tokens_procesados)

def guardar_texto(ruta_salida, texto_limpio):
    """Guarda el texto procesado en un archivo .txt."""
    with open(ruta_salida, 'w', encoding='utf-8') as f:
        f.write(texto_limpio)

if __name__ == "__main__":
    archivo_entrada = "libro.txt"
    archivo_salida = "libro_limpio_lematizado.txt"
    
    print("Cargando libro...")
    texto_raw = cargar_texto(archivo_entrada)
    
    print("Ejecutando proceso de normalización y lematización...")
    texto_procesado = limpiar_y_lematizar(texto_raw)
    
    print("Guardando resultado...")
    guardar_texto(archivo_salida, texto_procesado)
    
    print(f" Proceso finalizado con éxito. Resultado guardado en '{archivo_salida}'.")
