'''
Tutoriel à partir de TensorFlow
https://www.tensorflow.org/tutorials/quickstart/beginner?hl=fr
Commentaires d'explications ajoutés par Gemini pour améliorer la compréhension ligne par ligne
'''

import tensorflow as tf

#Montrer la version de Tensorflow
print("TensorFlow version:", tf.__version__)

#Charger un jeu de données MNIST
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalisation: Mise à l'échelle des valeurs de pixels
x_train, x_test = x_train / 255.0, x_test / 255.0


##CRÉER UN MODÈLE D'APPRENTISSAGE AUTOMATIQUE
# Utilisation d'un modèle Séquentiel simple pour la classification
model = tf.keras.models.Sequential([
  # Flatten: Transforme l'image 28x28 en un vecteur plat de 784 éléments
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  # Dense: Couche dense (fully connected) avec 128 neurones et fonction d'activation ReLU
  tf.keras.layers.Dense(128, activation='relu'),
  # Dropout: Couche pour aider à prévenir le surapprentissage (overfitting)
  tf.keras.layers.Dropout(0.2),
  # Dense: Couche de sortie avec 10 neurones (pour les 10 classes de 0 à 9)
  # Softmax: Transforme les sorties brutes (logits) en probabilités
  tf.keras.layers.Dense(10, activation='softmax')
])

# Tester le modèle pour obtenir les "logits" (scores bruts)
# (Optionnel - Pour comprendre la sortie du modèle avant softmax)
predictions = model(x_train[:1]).numpy()
print("\nLogits initiaux (pour le premier échantillon):", predictions)

# Définir la fonction de perte
# `from_logits=True` signifie que les sorties de la dernière couche sont des logits (non-normalisées)
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# COMPILER LE MODÈLE
# - optimizer='adam': Algorithme d'optimisation courant
# - loss='sparse_categorical_crossentropy': Fonction de perte appropriée pour la classification 
#   multi-classe lorsque les étiquettes sont des entiers (0, 1, 2, ...)
# - metrics=['accuracy']: Mesure que nous voulons suivre pendant l'entraînement
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. ENTRAÎNER LE MODÈLE
# Entraînement avec 5 époques
print("\n--- Début de l'Entraînement ---")
model.fit(x_train, y_train, epochs=5)
print("--- Entraînement Terminé ---\n")

# 5. ÉVALUER LE MODÈLE
# Tester les performances sur le jeu de données de test (non vu)
print("--- Évaluation du Modèle ---")
model.evaluate(x_test,  y_test, verbose=2)
print("--- Évaluation Terminée ---")

# 6. CRÉER UN MODÈLE À PROBABILITÉS (facultatif)
# Pour que le modèle renvoie directement les probabilités (Softmax), 
# on enveloppe le modèle entraîné dans une nouvelle séquence avec une couche Softmax finale.
probability_model = tf.keras.Sequential([
  model,
  tf.keras.layers.Softmax()
])

# Exemple d'utilisation du modèle de probabilités
print("\nPrédiction de probabilité pour le premier échantillon de test:")
print(probability_model(x_test[:1]).numpy())