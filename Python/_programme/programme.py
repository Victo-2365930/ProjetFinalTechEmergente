'''
Programme non terminé à partir de l'environnement Pac-Man Simple.
'''

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
from keras import layers

import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStack
import numpy as np # Outil de calculation de matrice
import ale_py

nb_episodes = 100

# -- Paramètre d'agent --
learning_rate = 0.01 
gamma = 0.99 

# Epsilon: Variable qui indique à quel point 
#   la décision est basée sur le hasard
#   1.0: Hasard complet
#   0.1: Presque aucune hasard
start_epsilon = 1.0 
final_epsilon = 0.1 
epsilon_decay = start_epsilon / (nb_episodes / 2)
epsilon_min = 0.1
epsilon_max = 1.0

replay_buffer_size = 10000
batch_size = 32
compteur_etapes = 0  # Pour suivre le nombre d'étape



# -- Paramètre d'environnement --
render_mode = "rgb_array"               # Rendu réel 'human' ou silencieux 'rgb_array'
#enviro_espace = (84, 84, 4)         # Dimension 84x84 Par 4 frames
frame_skip = 4                    # Ne pas utiliser les 4 premiers frames

env = gym.make(
    'ALE/Pacman-v5',
    render_mode = render_mode,
    frameskip = frame_skip
)










def environnement_pacman():

    try:

        #Démarrer le jeu
        gym.register_envs(ale_py)

        print("##\Initialisation de l'environnement/## ")
        env = gym.make(
            'ALE/Pacman-v5',
            render_mode = render_mode,
            frameskip = frame_skip
        )

        #Boucle d'épisode
        for episodes in range(nb_episodes):
            print(f"===== Épisode {episodes+1}/{nb_episodes} =====")
            obs, info = env.reset()

            #Initialiser l'info du nombre de vies (4 au départ)
            lives_prev = info.get("lives", 4)

            done = False

            while not done:
                #random
                action = env.action_space.sample()

                obs, reward, terminated, truncated, info = env.step(action)

                
                #Aller chercher le nombre de vie actuel            
                lives = info.get("lives", lives_prev)
                #Sortir de la boucle s'il a perdu une vie
                if lives < lives_prev:
                    break
                lives_prev = lives

                #Verifier si le jeu est terminé avant de refaire la boucle
                done = terminated or truncated

        print("##\Fin de la simulation/##")
        env.close()


    except Exception as e:
        print("Impossible de créer l'environnement")
        return

        
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    environnement_pacman()
