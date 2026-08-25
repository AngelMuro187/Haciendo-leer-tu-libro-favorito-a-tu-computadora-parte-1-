# Proyecto de Limpieza, Lematización y Vectorización de Texto (NLP)

Este proyecto amplía el **Checkpoint 2** integrando técnicas de **vectorización de texto** (Bag of Words y TF-IDF) sobre un texto procesado (`libro.txt`) utilizando Python, **spaCy** y **scikit-learn**.

## Estructura del Repositorio
- `libro.txt`: Documento en formato `.txt` a procesar.
- `limpieza_texto.py`: Script original del Checkpoint 2 (normalización y lematización).
- `vectorizacion_texto.py`: Script del Checkpoint 3 con la implementación de **Bag of Words (CountVectorizer)** y **TF-IDF (TfidfVectorizer)**.
- `requirements.txt`: Archivo de congelación de dependencias (actualizado con `scikit-learn` y `pandas`).
- `.gitignore`: Configuración para excluir el entorno virtual y archivos auxiliares.

## Novedades del Checkpoint 3
1. **Preprocesamiento:** Integración de la limpieza y lematización previamente desarrolladas.
2. **Bag of Words (BoW):** Conversión del texto a matriz de frecuencias de términos usando `CountVectorizer`.
3. **TF-IDF:** Ponderación de términos por su frecuencia inversa en el documento mediante `TfidfVectorizer`.

## Instrucciones de Ejecución

1. Crear y activar el entorno virtual:
   ```bash
   python -m venv venv
   # En Linux/macOS:
   source venv/bin/activate
   # En Windows:
   .\venv\Scripts\activate
   ```

2. Instalar las dependencias actualizadas:
   ```bash
   pip install -r requirements.txt
   ```

3. Ejecutar la vectorización:
   ```bash
   python vectorizacion_texto.py
   ```
