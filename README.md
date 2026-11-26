# WGAN-GP – Génération de visages (CelebA)

TP 2.2 du cours *Introduction to Deep Generative Models* : un **Wasserstein GAN avec pénalité de gradient** (WGAN-GP) en **PyTorch**, qui génère des visages en couleur (64 × 64) à partir du dataset [CelebA](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset).

📓 Notebook : [`Brosset_TP_2_2_WGAN_GP.ipynb`](Brosset_TP_2_2_WGAN_GP.ipynb)

## Idée

Un GAN classique est instable : le discriminateur peut devenir trop fort et le générateur n'apprend plus. Le WGAN-GP corrige ça :
- le discriminateur devient un **critique** qui donne un **score** (pas de Sigmoid), au lieu d'une probabilité vrai/faux ;
- la perte estime la **distance de Wasserstein** entre vraies et fausses images ;
- la **pénalité de gradient** force la norme du gradient du critique à rester proche de 1 entre vraies et fausses images, ce qui stabilise l'entraînement ;
- le critique est entraîné **5 fois** pour 1 mise à jour du générateur.

## Modèle

- **Critique** : 5 convolutions (3→64→128→256→512→1), BatchNorm, LeakyReLU, sortie linéaire
- **Générateur** : bruit z (128 dimensions) → 5 convolutions transposées, BatchNorm, LeakyReLU, sortie `Tanh`
- **Entraînement** : Adam (lr = 2e-4, β = (0.5, 0.999)), λ_GP = 10, sous-ensemble de 30 000 images

## Résultats

**Courbes d'entraînement** (1 époque, 235 itérations) : l'entraînement est stable, sans explosion. La perte du critique se stabilise près de 0. La valeur de la perte du générateur (~200) n'a pas de sens en soi : dans un WGAN, seule la différence entre les scores compte.

![Training losses](images/training_losses.png)

**Visages générés** (avec les poids pré-entraînés fournis) : réalistes et variés (cheveux, peau, fonds), mais parfois flous ou déformés.

![Generated faces](images/generated_faces.png)

## Lancer le notebook

Ouvrir `Brosset_TP_2_2_WGAN_GP.ipynb` dans [Google Colab](https://colab.research.google.com/) avec un **GPU**. Le dataset se télécharge via l'API Kaggle (un fichier `kaggle.json` est nécessaire).