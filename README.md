# Deep Learning Project — CIFAR-10: CNN vs Transfer Learning

Image classification on CIFAR-10 (60,000 colour images of 32×32 pixels, 10 balanced classes) with five
trainings: a dense network, two CNNs trained from scratch, and two transfer-learning models built on a
MobileNet pre-trained on ImageNet.

## Results on the test set (10,000 images, used once)

| Rank | Model | Test accuracy | Test macro F1 | Trainable parameters |
|---|---|---|---|---|
| 1 | 5 · Transfer learning, fine-tuning (MobileNet blocks 7–13 unfrozen) | **89.5 %** | 0.894 | 3,185,418 |
| 2 | 4 · Transfer learning, frozen MobileNet + new head | 81.1 % | 0.811 | 264,970 |
| 3 | 3 · Regularized CNN | 78.9 % | 0.788 | 357,034 |
| 4 | 2 · Baseline CNN (no regularization) | 72.0 % | 0.721 | 356,810 |
| 5 | 1 · MLP | 52.9 % | 0.527 | 1,707,274 |

![Ranking](figs/ranking.png)

The best model makes 1,054 errors out of 10,000. The most frequent confusions are dog → cat (119) and
cat → dog (98); 86 % of the errors stay inside the same group (an animal taken for another animal, a vehicle
for another vehicle).

![Confusion matrix](figs/confusion_matrix.png)

## Contents

- `CIFAR10_CNN_TransferLearning.ipynb`: the full notebook, executed (Keras 3).
- `models/`: best model of each training (lowest validation loss), `.keras` format.
- `history/`: loss / accuracy on the train and validation sets at every epoch (CSV).
- `configs/`: hyperparameters, architecture summary, number of parameters and training time of each model (JSON).
- `figs/`: all figures. `preds/`: predicted test probabilities, ranking and summary tables.
- `prepare_data.py`: how `data/cifar10.npz` was built (see the header of the file).
- `Texte_oral_CIFAR10.md`: script of the oral presentation and preparation for the questions (in French).

## Training method

Every training uses Adam, mini-batches of 128, a maximum of 200 epochs with early stopping on the validation
loss, `ReduceLROnPlateau`, a checkpoint of the best model, and a CSV log of the metrics.
Split: 45,000 train / 5,000 validation (stratified, seed 42) / 10,000 test (official test set).

## Running the notebook

Python 3.11+ and a recent Keras 3 are required (we used Keras 3.16; older versions cannot load the saved models).

```
pip install -r requirements.txt     # plus a Keras backend: tensorflow, or torch
jupyter notebook CIFAR10_CNN_TransferLearning.ipynb
```

The notebook reloads the saved models when they exist (`FORCE_RETRAIN = False`), so it runs in a few minutes
without retraining. The dataset file `data/cifar10.npz` (175 MB) is not in the repository: if it is missing,
the notebook downloads it from the `dataset-v1` release of this repository. The ImageNet weights of MobileNet are downloaded
automatically by Keras when model 4 is retrained.

Trainings 1, 2 and 4 were run with the TensorFlow backend on CPU; trainings 3 and 5 with the PyTorch backend
on a GPU (set the environment variable `KERAS_BACKEND=torch`). The saved `.keras` files load on either backend.
