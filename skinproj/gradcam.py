"""Grad-CAM for the flat functional models (target layer names in models.GRADCAM_LAYERS)."""
import cv2
import numpy as np
import tensorflow as tf
import keras

from .models import GRADCAM_LAYERS


def make_gradcam(model, img_uint8: np.ndarray, layer_name: str, class_idx=None):
    """Returns (heatmap[H,W] in 0..1 resized to the image, predicted/explained class index)."""
    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.output])
    x = tf.convert_to_tensor(img_uint8[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv, logits = grad_model(x, training=False)
        # NOTE: do NOT tf.cast(conv) before the gradient. Under mixed_float16 the cast creates a new tensor
        # that logits does not depend on, so tape.gradient(...) returns None. Differentiate w.r.t. the
        # original tensor and cast afterwards.
        logits32 = tf.cast(logits, tf.float32)
        if class_idx is None:
            class_idx = int(tf.argmax(logits32[0]))
        score = logits32[:, class_idx] * 1024.0   # scale-free for Grad-CAM; avoids float16 gradient underflow
    grads = tape.gradient(score, conv)
    if grads is None:
        raise RuntimeError(f"No gradient between layer '{layer_name}' and the output logits.")
    conv = tf.cast(conv, tf.float32)
    grads = tf.cast(grads, tf.float32)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * conv, axis=-1))[0].numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam = cv2.resize(cam, (img_uint8.shape[1], img_uint8.shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.clip(cam, 0, 1), class_idx


def overlay(img_uint8, cam, alpha=0.4):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return np.clip((1 - alpha) * img_uint8 + alpha * heat, 0, 255).astype(np.uint8)


def gradcam_examples(model, model_name, images, y_true, y_pred, class_names, out_png, per_class=2):
    """Grid of Grad-CAM overlays (first `per_class` test images of each true class). Returns verification dict."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    layer = GRADCAM_LAYERS[model_name]
    sel = []
    for k in range(len(class_names)):
        sel += list(np.where(np.asarray(y_true) == k)[0][:per_class])
    cols = 4
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    ok, finite, non_flat = 0, True, True
    for ax, i in zip(axes, sel):
        cam, cls = make_gradcam(model, images[i], layer, class_idx=int(y_pred[i]))
        finite &= bool(np.isfinite(cam).all())
        non_flat &= bool(cam.std() > 0 or cam.max() == 0)
        ax.imshow(overlay(images[i], cam))
        ax.set_title(f"true: {class_names[y_true[i]]}\npred: {class_names[y_pred[i]]}", fontsize=8)
        ax.axis("off")
        ok += 1
    for ax in axes[len(sel):]:
        ax.axis("off")
    fig.suptitle(f"Grad-CAM ({model_name}, layer {layer}) - highlights regions influencing the prediction; "
                 f"not a lesion segmentation", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return {"n_generated": ok, "all_finite": finite, "layer": layer, "png": str(out_png)}
