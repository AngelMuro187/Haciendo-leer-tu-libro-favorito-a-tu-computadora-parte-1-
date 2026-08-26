import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import PCA, TruncatedSVD

def cargar_texto(ruta_archivo):
    """Carga el texto original desde un archivo .txt."""
    with open(ruta_archivo, 'r', encoding='utf-8') as f:
        return f.read()

def preprocesar_y_lematizar(texto):
    """
    Etapa 1: Limpieza, Normalización y Lematización del Texto.
    """
    stop_words_es = {
        'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las', 'por', 'un', 'para', 'con', 'no', 'una', 
        'su', 'al', 'lo', 'como', 'más', 'pero', 'sus', 'le', 'ya', 'o', 'este', 'sí', 'porque', 'esta', 'son', 'entre',
        'está', 'cuando', 'muy', 'sin', 'sobre', 'también', 'me', 'hasta', 'hay', 'donde', 'quien', 'desde', 'todo', 
        'nos', 'durante', 'todos', 'uno', 'les', 'ni', 'contra', 'otros', 'ese', 'eso', 'ante', 'ellos', 'e', 'esto',
        'mí', 'antes', 'algunos', 'qué', 'unos', 'yo', 'otro', 'otras', 'otra', 'él', 'tanto', 'esa', 'estos', 'mucho',
        'quienes', 'nada', 'muchos', 'cual', 'poco', 'ella', 'estar', 'estas', 'algunas', 'algo', 'nosotros', 'della', 'dél'
    }
    
    parrafos = [p.strip() for p in texto.split('\n\n') if p.strip()]
    parrafos_limpios = []
    
    for parrafo in parrafos:
        texto_limpio = parrafo.lower()
        texto_limpio = re.sub(r'[^a-záéíóúñ\s]', '', texto_limpio)
        texto_limpio = re.sub(r'\s+', ' ', texto_limpio).strip()
        
        words = texto_limpio.split()
        tokens_filtrados = [w for w in words if w not in stop_words_es and len(w) > 2]
        
        if tokens_filtrados:
            parrafos_limpios.append(" ".join(tokens_filtrados))
            
    return parrafos_limpios

def vectorizacion_clasica(corpus):
    """
    Etapa 2: Vectorización Clásica (Bag of Words y TF-IDF).
    """
    vectorizer_bow = CountVectorizer()
    matriz_bow = vectorizer_bow.fit_transform(corpus)
    df_bow = pd.DataFrame(matriz_bow.toarray(), columns=vectorizer_bow.get_feature_names_out())
    
    vectorizer_tfidf = TfidfVectorizer()
    matriz_tfidf = vectorizer_tfidf.fit_transform(corpus)
    df_tfidf = pd.DataFrame(matriz_tfidf.toarray(), columns=vectorizer_tfidf.get_feature_names_out())
    
    return df_bow, df_tfidf, vectorizer_tfidf

def semantica_distribucional_lsa(matriz_tfidf, vectorizer):
    """
    Etapa 3: Semántica Distribucional (Embeddings densos mediante LSA / TruncatedSVD).
    """
    n_comp = min(2, matriz_tfidf.shape[0] - 1) if matriz_tfidf.shape[0] > 1 else 1
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    embeddings_terminos = svd.fit_transform(matriz_tfidf.T)
    vocabulario = vectorizer.get_feature_names_out()
    return embeddings_terminos, vocabulario

def generar_graficos_espacio_vectorial(df_tfidf, embeddings_lsa, vocab_lsa):
    """
    Etapa 4: Representación Gráfica de los Espacios Vectoriales (.png).
    """
    vocab_tfidf = list(df_tfidf.columns)
    matriz_tfidf = df_tfidf.values.T
    
    n_comp = min(2, matriz_tfidf.shape[1])
    pca_tfidf = PCA(n_components=n_comp)
    coords_tfidf = pca_tfidf.fit_transform(matriz_tfidf)
    
    plt.figure(figsize=(10, 7))
    plt.scatter(coords_tfidf[:, 0], coords_tfidf[:, 1] if coords_tfidf.shape[1] > 1 else np.zeros_like(coords_tfidf[:, 0]), color='#1f77b4', alpha=0.8, s=70, edgecolors='k')
    
    for i, palabra in enumerate(vocab_tfidf[:20]):
        y_val = coords_tfidf[i, 1] if coords_tfidf.shape[1] > 1 else 0
        plt.annotate(palabra, (coords_tfidf[i, 0], y_val), fontsize=9, xytext=(5, 5), textcoords='offset points')
        
    plt.title('Espacio Vectorial Clásico: Ponderación TF-IDF (PCA)', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Componente Principal 1')
    plt.ylabel('Componente Principal 2')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('espacio_vectorial_tfidf.png', dpi=300)
    plt.close()

    n_comp_lsa = min(2, embeddings_lsa.shape[1])
    pca_lsa = PCA(n_components=n_comp_lsa)
    coords_lsa = pca_lsa.fit_transform(embeddings_lsa)
    
    plt.figure(figsize=(10, 7))
    plt.scatter(coords_lsa[:, 0], coords_lsa[:, 1] if coords_lsa.shape[1] > 1 else np.zeros_like(coords_lsa[:, 0]), color='#d62728', alpha=0.8, s=70, edgecolors='k')
    
    for i, palabra in enumerate(vocab_lsa[:20]):
        y_val = coords_lsa[i, 1] if coords_lsa.shape[1] > 1 else 0
        plt.annotate(palabra, (coords_lsa[i, 0], y_val), fontsize=9, xytext=(5, 5), textcoords='offset points')
        
    plt.title('Espacio Vectorial Distribucional: Dense Embeddings (PCA)', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Dimensión Latente 1')
    plt.ylabel('Dimensión Latente 2')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('espacio_vectorial_distribucional.png', dpi=300)
    plt.close()

if __name__ == "__main__":
    archivo_entrada = "libro.txt"
    archivo_salida_texto = "libro_procesado.txt"
    
    print("1. Procesando texto...")
    texto_raw = cargar_texto(archivo_entrada)
    corpus_limpio = preprocesar_y_lematizar(texto_raw)
    
    with open(archivo_salida_texto, 'w', encoding='utf-8') as f:
        f.write("\n".join(corpus_limpio))
        
    print("2. Generando vectorizaciones...")
    df_bow, df_tfidf, vec_tfidf = vectorizacion_clasica(corpus_limpio)
    embeddings_lsa, vocab_lsa = semantica_distribucional_lsa(df_tfidf.values, vec_tfidf)
    
    print("3. Guardando gráficos .png...")
    generar_graficos_espacio_vectorial(df_tfidf, embeddings_lsa, vocab_lsa)
    print("¡Proceso completado!")
