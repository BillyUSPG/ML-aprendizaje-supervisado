
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# conjunto de datos
X = [
    [5, 1],
    [6, 2],
    [2, 5],
    [1, 6],
    [4, 2],
    [5, 1],
    [4, 3],
    [3, 4],  # dato adicional para entrenamiento/validación
    [7, 0],  # adicional
    [3, 1],  # adicional
]
y = [
    1,  # Aprueba
    1,
    0,
    0,
    1,
    1,
    1,
    0,  # correlaciona con [3,4]
    1,
    0
]

X = np.array(X)
y = np.array(y)

# Paso 3: dividir datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Paso 4: entrenar un modelo supervisado (Regresión logística)
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Paso 5: evaluar en el conjunto de prueba
y_pred_test = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred_test)

print(f"Precisión en el conjunto de prueba: {acc:.2f}")

# Paso 6: hacer una predicción con un nuevo dato
# Nuevo dato: horas_estudio = 5, horas_videojuegos = 1
nuevo_dato = [[4, 3]]
pred_nuevo = clf.predict(nuevo_dato)[0]
proba_nuevo = clf.predict_proba(nuevo_dato)[0][1]  # probabilidad de "Aprueba" (etiqueta 1)

print(f"Nueva entrada {nuevo_dato[0]} predicción: {'Aprueba' if pred_nuevo == 1 else 'No Aprueba'} "
      f"con probabilidad {proba_nuevo:.2f}")
