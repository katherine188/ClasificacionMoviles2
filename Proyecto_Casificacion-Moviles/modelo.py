from pathlib import Path
from time import perf_counter
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

VARIABLES = {'ram':'RAM (MB)', 'battery_power':'Batería (mAh)',
 'int_memory':'Almacenamiento (GB)', 'px_height':'Altura (px)', 'px_width':'Anchura (px)',
 'clock_speed':'Velocidad del procesador (GHz)', 'n_cores':'Núcleos', 'mobile_wt':'Peso (g)',
 'sc_h':'Altura física de pantalla (cm)', 'sc_w':'Ancho físico de pantalla (cm)',
 'fc':'Cámara frontal (MP)', 'pc':'Cámara principal (MP)', 'm_dep':'Grosor (cm)',
 'talk_time':'Tiempo de conversación (h)', 'four_g':'4G',
 'blue':'Bluetooth', 'dual_sim':'Doble SIM', 'three_g':'3G', 'touch_screen':'Pantalla táctil', 'wifi':'Wi-Fi'}
CLASES = ['Baja', 'Media', 'Alta', 'Muy alta']
GRUPOS = {f'Árbol ({n})':list(VARIABLES)[:n] for n in (5,10,15,20)}

def experimentar(datos):
    X, y = datos[list(VARIABLES)], datos['price_range']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    modelos = {f'Árbol ({n})':DecisionTreeClassifier(random_state=42) for n in (5,10,15,20)}
    filas, matrices = [], {}
    for nombre, modelo in modelos.items():
        cols = GRUPOS[nombre]
        inicio = perf_counter()
        modelo.fit(Xtr[cols], ytr)
        ajuste = perf_counter()-inicio
        inicio = perf_counter()
        pred = modelo.predict(Xte[cols])
        inferencia = perf_counter()-inicio
        filas.append({'Modelo':nombre,'Características':len(cols),'Exactitud':accuracy_score(yte,pred),
                      'Aciertos':int((pred==yte).sum()), 'Errores':int((pred!=yte).sum()), 'F1 macro':f1_score(yte,pred,average='macro'),'Ajuste (s)':ajuste,'Predicción (s)':inferencia})
        matrices[nombre] = confusion_matrix(yte,pred,labels=range(4))
    return modelos, pd.DataFrame(filas), matrices

if __name__ == '__main__':
    datos = pd.read_csv(Path(__file__).with_name('train.csv'))
    _, resultados, matrices = experimentar(datos)
    print(resultados.to_string(index=False))
    for nombre, matriz in matrices.items():
        print(nombre, '\n', matriz)
    resultados.to_csv(Path(__file__).with_name('resultados.csv'), index=False)
