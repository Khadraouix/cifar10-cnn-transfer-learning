"""The architectures compared in the project.

Every model takes raw uint8 images (64, 64, 3) in [0, 255] and outputs 10 class
probabilities. Pixel scaling and data augmentation are layers inside the model, so the
saved file is self-contained and augmentation is automatically disabled at inference.
"""
from . import config  # noqa: F401  (selects the Keras backend, must come before keras)

import keras
from keras import layers, regularizers

INPUT_SHAPE = (config.IMG_SIZE, config.IMG_SIZE, 3)


@keras.saving.register_keras_serializable(package="eurosat")
class RandomTranspose(layers.Layer):
    """Swap the height and width axes of each image with probability 0.5 (training only).

    Combined with random horizontal and vertical flips, this produces the 8 symmetries
    of a square (all flips and 90-degree rotations). It replaces RandomRotation and
    RandomZoom, which were about 20x slower than the rest of the model on this backend.
    """

    def __init__(self, seed=None, **kwargs):
        super().__init__(**kwargs)
        self.seed = seed
        self.seed_generator = keras.random.SeedGenerator(seed)

    def call(self, images, training=False):
        if not training:
            return images
        batch = keras.ops.shape(images)[0]
        swap = keras.random.uniform((batch, 1, 1, 1), seed=self.seed_generator) < 0.5
        return keras.ops.where(swap, keras.ops.transpose(images, (0, 2, 1, 3)), images)

    def get_config(self):
        return {**super().get_config(), "seed": self.seed}


def augmentation_layers():
    """Random label-preserving transformations, active only during training.

    A satellite image has no natural orientation, so flips and 90-degree rotations
    produce new, equally valid training examples.
    """
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        RandomTranspose(),
    ], name="augmentation")


def build_baseline_cnn():
    """Plain CNN: 3 x (Conv -> ReLU -> MaxPool), then Flatten and a dense classifier.

    No regularization at all. Most of its ~1.1 M parameters sit in the first Dense
    layer after Flatten (8*8*128 = 8192 inputs x 128 units).
    """
    return keras.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(config.NUM_CLASSES, activation="softmax"),
    ], name="baseline_cnn")


def conv_block(x, filters, l2):
    """Two (Conv -> BatchNorm -> ReLU) layers followed by 2x2 max pooling."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_regularizer=regularizers.l2(l2))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return layers.MaxPooling2D()(x)


def build_regularized_cnn(dropout=0.4, l2=1e-4):
    """Deeper CNN with the regularization techniques seen in class.

    - data augmentation (more varied training examples)
    - batch normalization (stabilizes training, slight regularizing effect)
    - L2 weight decay on the convolution kernels
    - global average pooling instead of Flatten + Dense (far fewer parameters)
    - dropout before the classifier
    """
    inputs = layers.Input(shape=INPUT_SHAPE)
    x = augmentation_layers()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128):
        x = conv_block(x, filters, l2)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="regularized_cnn")


def build_mobilenet(dropout=0.3, backbone_input_size=128, fine_tune_at=None):
    """Transfer learning from MobileNetV2 pre-trained on ImageNet.

    fine_tune_at=None : feature extraction, the whole backbone is frozen and only the
                        new 10-class head is trained.
    fine_tune_at=k    : fine-tuning, backbone layers from index k on are trainable too.

    The backbone is always called with training=False so that its BatchNormalization
    layers keep their ImageNet statistics, even when their weights are unfrozen.
    """
    backbone = keras.applications.MobileNetV2(
        input_shape=(backbone_input_size, backbone_input_size, 3),
        include_top=False, weights="imagenet")
    if fine_tune_at is None:
        backbone.trainable = False
    else:
        backbone.trainable = True
        for layer in backbone.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = layers.Input(shape=INPUT_SHAPE)
    x = augmentation_layers()(inputs)
    x = layers.Resizing(backbone_input_size, backbone_input_size)(x)  # 64 -> 128 px
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)   # MobileNetV2 expects [-1, 1]
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenet_transfer")


def build_model(run_name):
    """Build the (uncompiled) model of a run from its entry in config.RUNS."""
    params = config.RUNS[run_name]
    if run_name == "baseline_cnn":
        return build_baseline_cnn()
    if run_name == "regularized_cnn":
        return build_regularized_cnn(params["dropout"], params["l2"])
    if run_name in ("mobilenet_frozen", "mobilenet_finetuned"):
        return build_mobilenet(params["dropout"], params["backbone_input_size"],
                               params.get("fine_tune_at"))
    raise ValueError(f"Unknown run: {run_name}")


def count_params(model):
    """Return (trainable, non-trainable) parameter counts."""
    trainable = sum(w.numpy().size for w in model.trainable_weights)
    frozen = sum(w.numpy().size for w in model.non_trainable_weights)
    return int(trainable), int(frozen)
