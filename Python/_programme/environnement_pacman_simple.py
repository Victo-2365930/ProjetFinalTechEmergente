"""
Environnement Pacman simple sans agent d'entraînement
Actions aléatoires et sans entraînement
"""

import gymnasium as gym
import ale_py

# -- Paramètre d'agent --
nb_episodes = 1
compteur_etapes = 0          # Pour suivre le nombre d'étape

# -- Paramètre d'environnement --
render_mode = "human"         # Rendu réel 'human' ou silencieux 'rgb_array'
frame_skip = 4                    # Ne pas utiliser les 4 premiers frames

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
