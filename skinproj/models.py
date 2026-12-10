"""Custom CNN, MobileNetV2 and ResNet50 (transfer learning). All models take float32 images in [0,255], output LOGITS
for the six classes and carry their own preprocessing layer (so checkpoints are self-contained)."""
import tensorflow as tf
import keras
from keras import layers

GRADCAM_LAYERS = {"custom_cnn": "last_conv_act", "mobilenetv2": "out_relu", "resnet50": "conv5_block3_out"}
HEAD_LAYERS = {"head_gap", "head_dropout", "logits", "head_dense", "head_dropout2"}


@keras.saving.register_keras_serializable(package="skinproj")
class PreprocessLayer(layers.Layer):
    """mode: scale01 | tf (MobileNetV2: [-1,1]) | caffe (ResNet50: BGR mean subtraction). Computed in float32."""

    def __init__(self, mode="scale01", **kwargs):
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, x):
        x = tf.cast(x, tf.float32)
        if self.mode == "scale01":
            return x / 255.0
        if self.mode == "tf":
            return x / 127.5 - 1.0
        if self.mode == "caffe":
            x = x[..., ::-1]
            return x - tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)
        raise ValueError(self.mode)

    def get_config(self):
        cfg = super().get_config()
        cfg["mode"] = self.mode
        return cfg


def configure_precision(cfg_train: dict) -> str:
    gpus = tf.config.list_physical_devices("GPU")
    mp = cfg_train.get("mixed_precision", "auto")
    use = (mp is True) or (mp == "auto" and len(gpus) > 0)
    keras.mixed_precision.set_global_policy("mixed_float16" if use else "float32")
    return keras.mixed_precision.global_policy().name


def _conv_bn_relu(x, f, name=None):
    x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu", name=name)(x)


def build_custom_cnn(n_classes, size):
    inp = keras.Input((size, size, 3), name="image")
    x = PreprocessLayer("scale01")(inp)
    filters = [32, 64, 128, 256]
    for bi, f in enumerate(filters):
        x = _conv_bn_relu(x, f)
        x = _conv_bn_relu(x, f, name="last_conv_act" if bi == len(filters) - 1 else None)
        if bi < len(filters) - 1:
            x = layers.MaxPooling2D()(x)
            x = layers.Dropout(0.1)(x)
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.3, name="head_dropout2")(x)
    out = layers.Dense(n_classes, dtype="float32", name="logits")(x)
    return keras.Model(inp, out, name="custom_cnn")


def build_transfer(name, n_classes, size, pretrained=True):
    inp = keras.Input((size, size, 3), name="image")
    weights = "imagenet" if pretrained else None
    if name == "mobilenetv2":
        x = PreprocessLayer("tf")(inp)
        base = keras.applications.MobileNetV2(include_top=False, weights=weights, input_tensor=x)
    elif name == "resnet50":
        x = PreprocessLayer("caffe")(inp)
        base = keras.applications.ResNet50(include_top=False, weights=weights, input_tensor=x)
    else:
        raise ValueError(name)
    x = layers.GlobalAveragePooling2D(name="head_gap")(base.output)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    out = layers.Dense(n_classes, dtype="float32", name="logits")(x)
    return keras.Model(inp, out, name=name)


def build_model(name, n_classes, size, pretrained=True):
    if name == "custom_cnn":
        return build_custom_cnn(n_classes, size)
    return build_transfer(name, n_classes, size, pretrained)


def set_trainable(model, mode, unfreeze_last=40):
    """mode: 'all' (everything trainable) | 'head' (backbone frozen) | 'finetune' (last N backbone layers, BN frozen)."""
    backbone = [l for l in model.layers if l.name not in HEAD_LAYERS and not isinstance(l, keras.layers.InputLayer)]
    if mode == "all":
        for l in model.layers:
            l.trainable = True
        return
    for l in backbone:
        l.trainable = False
    if mode == "finetune":
        for l in backbone[-unfreeze_last:]:
            if not isinstance(l, layers.BatchNormalization):
                l.trainable = True
    for l in model.layers:
        if l.name in HEAD_LAYERS:
            l.trainable = True


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model


def load_model(path):
    return keras.models.load_model(path, compile=False, custom_objects={"PreprocessLayer": PreprocessLayer})


def count_params(model):
    return {"total": int(model.count_params()),
            "trainable": int(sum(int(tf.size(w)) for w in model.trainable_weights))}
