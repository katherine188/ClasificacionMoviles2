# Eficiencia de los árboles de decisión en la clasificación de teléfonos móviles

**Autora:** Katherine Alvarez Amador  
**Asignatura:** Introducción a la Inteligencia Artificial  
**Carrera:** Ingeniería Informática, tercer año  
**Universidad:** Universidad de Pinar del Río

## Descripción del proyecto

Este proyecto desarrolla un sistema de inteligencia artificial capaz de clasificar teléfonos móviles en cuatro gamas de precios (baja, media, alta y muy alta) a partir de sus características técnicas. Su propósito es determinar si resulta más eficiente utilizar 5, 10, 15 o 20 características para realizar la clasificación.

Se implementan cuatro árboles de decisión independientes mediante aprendizaje automático supervisado. Todos utilizan el mismo algoritmo y configuración, pero reciben conjuntos acumulativos de características. No se utiliza KNN, Random Forest ni redes neuronales en esta versión.

## Objetivo e hipótesis

Determinar cuál de los cuatro modelos ofrece el mejor equilibrio entre exactitud, cantidad de información necesaria y tiempo de procesamiento. La hipótesis plantea que utilizar más características no garantiza mejores resultados.

## Datos y metodología

Se utiliza el dataset público [Mobile Price Classification](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification), de Kaggle. Contiene 2.000 registros etiquetados, 20 características técnicas y cuatro categorías de 500 registros cada una.

Se realiza una división estratificada del 80 % para entrenamiento (1.600 registros) y 20 % para prueba (400 registros), con semilla aleatoria 42. Los cuatro árboles se evalúan con los mismos registros de prueba. Se utiliza DecisionTreeClassifier con criterio Gini.

| Modelo | Características utilizadas |
|---|---|
| Árbol (5) | RAM, batería, almacenamiento interno, altura y ancho de resolución |
| Árbol (10) | Las anteriores + velocidad del procesador, núcleos, peso, altura y ancho físico de pantalla |
| Árbol (15) | Las anteriores + cámara frontal, cámara principal, grosor, tiempo de conversación y 4G |
| Árbol (20) | Las anteriores + Bluetooth, doble SIM, 3G, pantalla táctil y Wi-Fi |

## Tecnologías

- Python: lenguaje de programación.
- Scikit-learn: entrenamiento, predicción y evaluación de los árboles.
- Pandas: lectura y procesamiento del dataset.
- Matplotlib: representación gráfica de resultados.
- Streamlit: interfaz interactiva.
- Visual Studio Code: entorno de desarrollo.

## Resultados experimentales

| Modelo | Exactitud | F1 macro | Aciertos | Errores | Ajuste (s) | Predicción (s) |
|---|---:|---:|---:|---:|---:|---:|
| Árbol (5) | 88,50 % | 88,53 % | 354 | 46 | 0,0213 | 0,0036 |
| Árbol (10) | 85,50 % | 85,52 % | 342 | 58 | 0,0179 | 0,0026 |
| Árbol (15) | 84,25 % | 84,30 % | 337 | 63 | 0,0260 | 0,0027 |
| Árbol (20) | 82,25 % | 82,29 % | 329 | 71 | 0,0238 | 0,0028 |

## Conclusiones

El árbol de cinco características es la alternativa recomendada entre las cuatro configuraciones evaluadas. Obtuvo la mayor exactitud y F1 macro, clasificó correctamente 354 de los 400 registros de prueba y utilizó un 75 % menos de características que el árbol de 20. Su exactitud fue superior en 6,25 puntos porcentuales.

El árbol de 10 características fue el más rápido en la ejecución medida, pero las diferencias temporales fueron pequeñas y pueden variar entre ejecuciones. Los resultados respaldan la hipótesis inicial. No demuestran que cinco sea la cantidad óptima para cualquier dataset ni que la combinación seleccionada sea la mejor posible. El sistema predice gamas del dataset histórico, no precios actuales en dinero.

## Interfaz

- **Datos:** descripción del dataset y características utilizadas.
- **Comparación:** métricas, gráficas y matrices de confusión de los cuatro árboles.
- **Clasificar teléfono:** introducción manual de características y predicción de la gama.

## Archivos principales

- `app.py`: interfaz Streamlit.
- `modelo.py`: entrenamiento y evaluación.
- `train.csv`: dataset original (debe estar en la carpeta del proyecto).
- `requirements.txt`: dependencias.
- Informe Word, presentación PowerPoint y guía de exposición: documentación académica.

## Instalación y ejecución (Windows)

Abrir la carpeta del proyecto en Visual Studio Code. Si todavía no existe el entorno virtual, ejecutar:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para iniciar la aplicación:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abrir http://localhost:8501 si el navegador no se inicia automáticamente. Para detener la aplicación, pulsar Ctrl+C en la terminal.
