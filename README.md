# Sistema de Recomendacion de Peliculas con NLP

## Objetivo del trabajo

El objetivo del trabajo es desarrollar un pipeline de Ciencia de Datos aplicado al dataset **TMDB 5000 Movies**, usando tecnicas de Procesamiento de Lenguaje Natural (NLP) y aprendizaje automatico para clasificar peliculas segun su genero principal a partir de informacion textual.

El proyecto busca apoyar un sistema de recomendacion basado en contenido, especialmente util para reducir el problema de *cold start*, ya que permite analizar una pelicula nueva desde sus caracteristicas textuales sin depender de calificaciones o historial previo de usuarios.

## Alumnos participantes

- Johan Quispe Quintana - u202310543
- Juan Jose Rodriguez Velasquez - u202317894
- Juan Diego Adrian Sanchez Sanchez - u202221147

## Breve descripcion del dataset

El dataset utilizado es **TMDB 5000 Movies**, disponible publicamente en Kaggle y basado en informacion de The Movie Database (TMDB). Contiene **4,803 peliculas** y **20 atributos**, entre ellos:

- `title`: titulo de la pelicula.
- `overview`: sinopsis o descripcion textual.
- `genres`: lista de generos en formato JSON.
- `keywords`: palabras clave relacionadas con la pelicula.
- `production_companies`: companias productoras.
- `popularity`, `vote_average`, `vote_count`, `budget`, `revenue`, entre otros atributos numericos y categoricos.

Para el modelo final se construyo una variable objetivo llamada `main_genre`, tomando el primer genero registrado como genero principal. Debido al desbalance de clases, la modelizacion se enfoco en los seis generos mas representativos: **Drama, Comedy, Action, Adventure, Horror y Crime**.

Asegúrate de que los archivos app.py, modelo_nlp.pkl y datos_test.csv estén en la misma carpeta. En tu terminal (con el entorno activado), ejecuta:

streamlit run app.py


Se abrirá automáticamente una pestaña en tu navegador web local (generalmente en http://localhost:8501)

## Conclusiones

El trabajo demostro que es posible construir un modelo de clasificacion de genero a partir de texto usando NLP. El pipeline final incluyo limpieza de datos, normalizacion textual, enriquecimiento del texto con `title`, `tagline`, `overview`, `keywords` y `production_companies`, vectorizacion TF-IDF y comparacion de modelos supervisados.

El mejor modelo fue **LinearSVC**, con un **Accuracy de 61.59%** y un **F1-Score Macro de 0.5412** sobre el conjunto de prueba. Este resultado supera la meta de 0.60 de accuracy y valida el uso de modelos lineales sobre representaciones TF-IDF para tareas de clasificacion multiclase en texto.

Como trabajo futuro, se propone explorar enfoques de clasificacion multilabel, ya que una pelicula puede pertenecer a mas de un genero, y evaluar modelos basados en embeddings contextuales como BERT o Transformers para capturar mejor relaciones semanticas complejas.

## Licencia

Este proyecto se presenta con fines academicos para el curso **Aplicaciones de Data Science (CC219)**. El dataset TMDB 5000 Movies pertenece a sus respectivos autores y debe usarse respetando las condiciones de la fuente original en Kaggle y The Movie Database.

Para el codigo desarrollado en este repositorio, se sugiere una licencia **MIT**, permitiendo su uso, modificacion y distribucion con atribucion correspondiente.
