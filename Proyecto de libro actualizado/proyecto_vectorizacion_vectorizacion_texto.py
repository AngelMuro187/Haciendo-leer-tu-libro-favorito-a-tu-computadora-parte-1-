import re
import spacy
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def cargar_texto(ruta_archivo):
    """Carga el texto original desde un archivo .txt."""
    with open(ruta_archivo, 'r', encoding='utf-8') as f:
        return f.read()

def preprocesar_y_lematizar(texto):
    """
    Aplica el flujo de limpieza del Checkpoint 2:
    - Normalización (minúsculas y eliminación de puntuación/números)
    - Lematización y filtrado de stop words usando spaCy
    Retorna una lista de oraciones/párrafos procesados.
    """
    # 1. Dividir por párrafos para utilizarlos como documentos individuales
    parrafos = [p.strip() for p in texto.split('\n\n') if p.strip()]
    
    # 2. Cargar modelo en español de spaCy
    try:
        nlp = spacy.load("es_core_news_sm")
    except OSError:
        raise OSError("El modelo 'es_core_news_sm' no está instalado. Ejecuta: python -m spacy download es_core_news_sm")
    
    parrafos_limpios = []
    
    for parrafo in parrafos:
        # Normalización a minúsculas y eliminación de caracteres no alfabéticos
        texto_limpio = parrafo.lower()
        texto_limpio = re.sub(r'[^a-záéíóúñ\s]', '', texto_limpio)
        texto_limpio = re.sub(r'\s+', ' ', texto_limpio).strip()
        
        # Procesar con spaCy
        doc = nlp(texto_limpio)
        
        # Lematización y remoción de stop words
        tokens = [
            token.lemma_ 
            for token in doc 
            if not token.is_stop and not token.is_punct and len(token.text) > 1
        ]
        
        if tokens:
            parrafos_limpios.append(" ".join(tokens))
            
    return parrafos_limpios

def aplicar_bag_of_words(corpus):
    """
    Aplica Bag of Words (CountVectorizer) al corpus de texto.
    """
    vectorizer = CountVectorizer()
    matriz_bow = vectorizer.fit_transform(corpus)
    vocabulario = vectorizer.get_feature_names_out()
    
    df_bow = pd.DataFrame(matriz_bow.toarray(), columns=vocabulario)
    return df_bow, vectorizer

def aplicar_tf_idf(corpus):
    """
    Aplica TF-IDF (TfidfVectorizer) al corpus de texto.
    """
    tfidf = TfidfVectorizer()
    matriz_tfidf = tfidf.fit_transform(corpus)
    vocabulario = tfidf.get_feature_names_out()
    
    df_tfidf = pd.DataFrame(matriz_tfidf.toarray(), columns=vocabulario)
    return df_tfidf, tfidf

if __name__ == "__main__":
    archivo_entrada = "libro.txt"
    
    print("1. Cargando y preprocesando el texto...")
    raw_text = cargar_texto(archivo_entrada)
    corpus_procesado = preprocesar_y_lematizar(raw_text)
    
    print(f"-> Corpus preparado con {len(corpus_procesado)} documentos (párrafos).")
    
    print("
2. Aplicando Vectorización: Bag of Words (BoW)...")
    df_bow, _ = aplicar_bag_of_words(corpus_procesado)
    print("Forma de la matriz BoW:", df_bow.shape)
    print("
Muestra del DataFrame de BoW (primeras 5 características):")
    print(df_bow.iloc[:, :5])
    
    print("
3. Aplicando Vectorización: TF-IDF...")
    df_tfidf, _ = aplicar_tf_idf(corpus_procesado)
    print("Forma de la matriz TF-IDF:", df_tfidf.shape)
    print("
Muestra del DataFrame de TF-IDF (primeras 5 características):")
    print(df_tfidf.iloc[:, :5])
    
    # Guardar resultados en archivos CSV para verificación
    df_bow.to_csv("resultado_bow.csv", index=False)
    df_tfidf.to_csv("resultado_tfidf.csv", index=False)
    print("
Resultados exportados exitosamente a 'resultado_bow.csv' y 'resultado_tfidf.csv'.")
