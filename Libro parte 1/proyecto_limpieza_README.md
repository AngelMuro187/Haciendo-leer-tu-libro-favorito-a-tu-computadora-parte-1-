# Proyecto de Limpieza y Lematización de Texto (NLP)

Este proyecto realiza la limpieza, normalización y lematización de un texto (`libro.txt`) utilizando Python y la librería **spaCy** para la asignatura de Procesamiento de Lenguaje Natural.

## Estructura del Repositorio
- `libro.txt`: Documento en formato `.txt` a procesar.
- `limpieza_texto.py`: Script de Python con las etapas de normalización, filtrado de stop words y lematización.
- `requirements.txt`: Archivo de congelación de dependencias.
- `.gitignore`: Configuración para excluir carpetas y archivos auxiliares.

## Instrucciones de Ejecución

1. Crear y activar el entorno virtual:
   ```bash
   python -m venv venv
   # En Linux/macOS:
   source venv/bin/activate
   # En Windows:
   .\venv\Scripts\activate
   ```

2. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Ejecutar el script:
   ```bash
   python limpieza_texto.py
   ```
