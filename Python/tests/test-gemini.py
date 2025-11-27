'''
Généré par Gemini
Test de vérification des prérequis de Tensor Flow
'''

import tensorflow as tf
import numpy as np
import time
import sys

# Vérification initiale pour s'assurer que TensorFlow est importé
print("TensorFlow importé. Version :", tf.__version__)

# Vérifie si le GPU est visible, ce qui est crucial pour la performance
gpus = tf.config.list_physical_devices('GPU')
if not gpus:
    print("ATTENTION : Aucun GPU visible. Le test s'exécutera sur le CPU, ce qui sera plus lent.")
else:
    print(f"✅ {len(gpus)} GPU(s) visible(s). Le test s'exécutera sur : {gpus[0].name}")

print("\n" + "="*50)
print("DÉBUT DE L'ENTRAINEMENT DE TEST (Vérification GPU/CPU)")
print("="*50)

# --- 1. Préparation des données synthétiques (pour simuler une tâche simple) ---
# En RL, les états sont souvent des images (haute dimension) ou des vecteurs d'états (faible dimension).
# Ici, nous simulons une entrée simple (10 caractéristiques) pour une classification binaire (0 ou 1).

# Nombre d'échantillons
N_samples = 5000 
# Dimension d'entrée (taille de l'état/observation)
input_dim = 10 
# Nombre de classes de sortie (simule une classification simple)
output_classes = 2

# Créer des données aléatoires (entrées X) et des étiquettes aléatoires (sorties y)
X_train = np.random.rand(N_samples, input_dim).astype(np.float32)
y_train = np.random.randint(output_classes, size=N_samples)

# Convertir en Tenseurs TensorFlow
# Le placement de ces tenseurs devrait se faire sur le GPU si disponible
X_train_tf = tf.constant(X_train)
y_train_tf = tf.constant(y_train)

# --- 2. Définition du modèle (Un petit réseau de neurones) ---
# En RL, vous utiliseriez un DQN ou A2C, mais ce modèle simple suffit pour un test de performance.
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(input_dim,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(output_classes, activation='softmax')
])

# --- 3. Compilation et Entrainement ---
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Nombre d'epochs pour l'entraînement
EPOCHS = 6

start_time = time.time()

print(f"Début de l'entraînement pour {EPOCHS} epochs...")

# L'entraînement est l'étape où le GPU/CPU est le plus sollicité
history = model.fit(X_train_tf, y_train_tf, epochs=EPOCHS, verbose=1)

end_time = time.time()
duration = end_time - start_time

print("="*50)
print("RÉSULTATS DU TEST DE PERFORMANCE :")
print(f"Durée totale de l'entraînement ({EPOCHS} epochs) : {duration:.4f} secondes")
print(f"Temps moyen par epoch : {duration / EPOCHS:.4f} secondes")
print("="*50)

# Le test de performance est concluant si le temps d'entraînement est très court
# (moins d'une seconde pour ce modèle simple, ou quelques secondes si le CPU est utilisé).

print("Test terminé. Si le temps est court et la mémoire GPU a augmenté (vérifiez avec nvidia-smi), l'environnement fonctionne bien.")