from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from modelo import VARIABLES, CLASES, GRUPOS, experimentar

st.set_page_config(page_title='Mobile Classifier', page_icon='📱', layout='wide')
st.title('Mobile Classifier')
st.caption('Cuatro árboles de decisión con 5, 10, 15 y 20 características')
ruta = Path(__file__).with_name('train.csv')
if not ruta.exists():
    st.error('Falta train.csv. Conserva el archivo original junto a app.py.')
    st.stop()
datos = pd.read_csv(ruta)
requeridas = [*VARIABLES, 'price_range']
if not set(requeridas).issubset(datos.columns):
    st.error('Faltan columnas: '+', '.join(sorted(set(requeridas)-set(datos.columns))))
    st.stop()
if datos[requeridas].isna().any().any() or set(datos.price_range) != set(range(4)):
    st.error('El CSV debe contener las cuatro clases y no tener valores faltantes.')
    st.stop()
@st.cache_resource
def entrenar(df):
    return experimentar(df)
modelos, resultados, matrices = entrenar(datos)
a,b,c = st.tabs(['Datos','Comparación','Clasificar teléfono'])
with a:
    st.metric('Registros',len(datos))
    st.dataframe(datos[requeridas].head(20))
    st.bar_chart(datos.price_range.map(dict(enumerate(CLASES))).value_counts().reindex(CLASES))
    st.subheader('Características por modelo')
    for nombre, cols in GRUPOS.items():
        st.write(nombre+': '+', '.join(VARIABLES[v] for v in cols))
with b:
    st.dataframe(resultados,hide_index=True)
    mejor = resultados.loc[resultados['Exactitud'].idxmax()]
    st.write(f"Mayor exactitud: {mejor['Modelo']} ({mejor['Exactitud']:.2%}). En caso de empate se muestra el modelo con menos variables.")
    st.caption('La eficiencia también depende del número de variables y los tiempos; no se declara un ganador global automáticamente.')
    st.download_button('Descargar resultados CSV', resultados.to_csv(index=False).encode('utf-8-sig'), 'resultados.csv')
    fig, ax = plt.subplots(figsize=(9,4))
    resultados.set_index('Modelo')[['Exactitud','F1 macro']].plot.bar(ax=ax,rot=0)
    ax.set_ylim(0,1); ax.set_ylabel('Puntuación'); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.caption('Todos los modelos usan los mismos registros de entrenamiento y prueba. Los tiempos pueden variar entre ejecuciones.')
    for i,(nombre,matriz) in enumerate(matrices.items()):
        if i%2==0: columnas=st.columns(2)
        fig,ax=plt.subplots(figsize=(5,4))
        ConfusionMatrixDisplay(matriz,display_labels=CLASES).plot(ax=ax,colorbar=False)
        ax.set(title=nombre,xlabel='Predicción',ylabel='Clase real')
        columnas[i%2].pyplot(fig); plt.close(fig)
with c:
    st.info('Introduce características de un teléfono. Los valores iniciales son ejemplos, no datos verificados de un dispositivo real.')
    cantidad=st.selectbox('Cantidad de características disponibles',[5,10,15,20],index=3)
    with st.form('telefono'):
        valores={}
        for i,(v,etiqueta) in enumerate(list(VARIABLES.items())[:cantidad]):
            if i%5==0: st.markdown(f'**Características {i+1}–{i+5}**')
            if v in {'blue','dual_sim','three_g','four_g','touch_screen','wifi'}:
                valores[v]=int(st.selectbox(etiqueta,[0,1],format_func=lambda x:'Sí' if x else 'No',key=v))
            elif v in {'clock_speed','m_dep'}:
                valores[v]=st.number_input(etiqueta,min_value=float(datos[v].min()),max_value=float(datos[v].max()),value=float(datos[v].median()),step=0.1,key=v)
            else:
                valores[v]=st.number_input(etiqueta,min_value=int(datos[v].min()),max_value=int(datos[v].max()),value=int(datos[v].median()),key=v)
        enviar=st.form_submit_button('Clasificar teléfono')
    if enviar:
        if valores['px_height']>valores['px_width']:
            st.warning('En este dataset la altura en píxeles no debe superar la anchura.')
        else:
            disponibles=[(n,m) for n,m in modelos.items() if len(GRUPOS[n])<=cantidad]
            for columna,(nombre,modelo) in zip(st.columns(len(disponibles)),disponibles):
                nuevo=pd.DataFrame([valores],columns=GRUPOS[nombre])
                columna.metric(nombre,CLASES[int(modelo.predict(nuevo)[0])])
            st.caption('Solo se muestran modelos para los que se introdujeron todas las características necesarias.')
