# Projet Deep Learning — CIFAR-10 : CNN vs Transfer Learning

- `Projet_CIFAR10_CNN_TransferLearning.ipynb` : notebook complet, exécuté (Keras / TensorFlow 2.20).
- `models/` : meilleur modèle de chaque entraînement (val loss minimale), format `.keras`.
- `history/` : historique loss / accuracy (train et val) à chaque époque, en CSV.
- `configs/` : hyperparamètres, architecture, nombre de paramètres, durée, pour chaque modèle (JSON).
- `figs/` : toutes les figures. `preds/` : probabilités prédites sur le test, classement, résumé.
- `prepare_data.py` : recrée `data/cifar10.npz` (voir l'en-tête du fichier).

Le notebook recharge les modèles sauvegardés s'ils existent (`FORCE_RETRAIN = False`).
Les poids ImageNet de MobileNet sont téléchargés automatiquement par Keras.

| Modèle | Accuracy test | F1 macro test |
|---|---|---|
| TL fine-tuning (MobileNet) | 84,2 % | 0,842 |
| TL MobileNet gelé | 81,1 % | 0,811 |
| CNN régularisé | 72,1 % | 0,714 |
| CNN baseline | 72,0 % | 0,721 |
| MLP | 52,9 % | 0,527 |
