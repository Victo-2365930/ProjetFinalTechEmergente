'''
Créé par Gemini
Fonction d'affichage des versions prérequis pour le projet

'''

import tensorflow as tf
import subprocess
import sys

# ==============================================================================
# Fonctions d'affichage et de vérification
# ==============================================================================

def print_separator(title):
    print("\n" + "=" * 60)
    print(f"{' ' * ((60 - len(title)) // 2)}{title}")
    print("=" * 60)

def check_system_info():
    # 1. Pilote NVIDIA et CUDA (via nvidia-smi)
    print("-> Exécution de 'nvidia-smi' pour le Pilote et la Version Max. de CUDA...")
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
        lines = result.stdout.split('\n')
        driver_version = "Non trouvé"
        cuda_max_version = "Non trouvé"

        for line in lines:
            if "Driver Version:" in line:
                try:
                    driver_version = line.split("Driver Version:")[1].split("CUDA Version:")[0].strip()
                    cuda_max_version = line.split("CUDA Version:")[1].strip()
                except IndexError:
                    pass

        print(f"   Pilote NVIDIA (Driver Version) : {driver_version}")
        print(f"   CUDA Max. Supportée (par le Pilote) : {cuda_max_version}")
        
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("   ❌ ATTENTION : La commande 'nvidia-smi' n'a pas pu être exécutée.")

def format_cudnn(cudnn_v_str):
    """Tente de formater un nombre cuDNN (ex: '8904') en '8.9.4'."""
    if isinstance(cudnn_v_str, str) and cudnn_v_str.isdigit() and len(cudnn_v_str) >= 3:
        # Assumons un format MAJEUR MINEUR PATCH
        return f"{cudnn_v_str[0]}.{cudnn_v_str[1]}.{cudnn_v_str[2:]}"
    return cudnn_v_str

def check_tensorflow_info():
    # 2. Informations de TensorFlow
    print(f"-> Version de TensorFlow : {tf.__version__}")

    # Utilisons la méthode la plus robuste pour TF 2.x
    try:
        from tensorflow.python.platform import build_info as build
        
        build_info = build.build_info
        cuda_v = build_info.get('cuda_version', 'Non trouvé')
        cudnn_v = build_info.get('cudnn_version', 'Non trouvé')
        
        print("-" * 60)
        print("   [Versions de Compilation - Méthode platform.build_info]")
        print(f"   CUDA utilisée par TF : {cuda_v}")
        print(f"   cuDNN utilisée par TF : {format_cudnn(cudnn_v)}")
        
    except Exception as e:
        # En cas d'erreur de platform.build_info, tentons l'ancienne méthode et affichons le message standard
        print("-" * 60)
        print("   [Versions de Compilation - Méthode sysconfig.get_build_info]")
        try:
            build_info_sys = tf.sysconfig.get_build_info()
            cuda_v_sys = build_info_sys.get('cuda_version', 'Non trouvé')
            cudnn_v_sys = build_info_sys.get('cudnn_version', 'Non trouvé')
            
            print(f"   CUDA utilisée par TF : {cuda_v_sys}")
            print(f"   cuDNN utilisée par TF : {format_cudnn(cudnn_v_sys)}")
        except Exception:
            print(f"   Erreur : Impossible d'extraire les versions de compilation (Erreur TF : {e})")
            
        # Piste pour TF 2.20
        print("\n   INFO : TensorFlow 2.20.0 utilise généralement CUDA 12.3 et cuDNN 8.9.")
        
    # 3. Vérification de la visibilité des GPU
    print("-" * 60)
    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        print(f"✅ GPU(s) visibles par TensorFlow : {len(gpus)}")
        for gpu in gpus:
            # Pourrait aussi tenter d'afficher le nom du GPU ici
            print(f"   - {gpu.name}")
    else:
        print("❌ Aucun GPU visible par TensorFlow. L'accélération ne fonctionne pas.")
        print("(Vérifiez la compatibilité entre Pilote (580.95.05) et TF (2.20.0 / CUDA 12.3))")

# ==============================================================================
# Exécution principale
# ==============================================================================

if __name__ == "__main__":
    if sys.version_info[0] < 3:
        print("Ce script nécessite Python 3 ou une version ultérieure.")
        sys.exit(1)
        
    print_separator("VÉRIFICATION DES VERSIONS NVIDIA / TENSORFLOW")
    check_system_info()
    
    print_separator("VERSIONS UTILISÉES DANS L'ENVIRONNEMENT TENSORFLOW")
    check_tensorflow_info()
    print_separator("FIN")