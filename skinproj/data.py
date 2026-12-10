"""Image preprocessing (done ONCE into a uint8 .npy cache) and tf.data pipelines with augmentation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .utils import log


def preprocess_pil(img: Image.Image, size: int) -> np.ndarray:
    """EXIF-orient -> RGB -> centre square crop -> resize. The SAME function is used for the cache and for inference."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def _load(path, size):
    with Image.open(path) as im:
        return preprocess_pil(im, size)


def build_cache(paths, out_file, size: int, workers=8):
    """Writes images[N,size,size,3] uint8 to out_file (np.memmap-able .npy). Row i corresponds to paths[i]."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.uint8, shape=(len(paths), size, size, 3))
    failures = []

    def work(i):
        try:
            mm[i] = _load(paths[i], size)
            return None
        except Exception as e:
            return (i, repr(e))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(work, range(len(paths))):
            if r:
                failures.append(r)
    mm.flush()
    del mm
    log(f"cache written: {out_file} ({len(paths)} images, {len(failures)} failures)")
    return failures


def open_cache(path):
    return np.load(path, mmap_mode="r")


def class_weights(labels: np.ndarray, n_classes: int) -> dict:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return {i: float(w[i]) for i in range(n_classes)}


def make_dataset(images, indices, labels, batch_size, training, seed=42):
    """tf.data pipeline reading rows from the memory-mapped cache. Yields float32 images in [0,255] (the models carry
    their own preprocessing layer). Augmentation only when training=True."""
    import tensorflow as tf
    import keras

    size = images.shape[1]
    indices = np.asarray(indices, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((indices, labels))
    if training:
        ds = ds.shuffle(len(indices), seed=seed, reshuffle_each_iteration=True)

    def read(i):
        return np.ascontiguousarray(images[int(i)])

    def load(i, y):
        img = tf.numpy_function(read, [i], tf.uint8)
        img.set_shape((size, size, 3))
        return img, y

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    if training:
        aug = keras.Sequential([
            keras.layers.RandomRotation(0.06, fill_mode="reflect"),
            keras.layers.RandomZoom(0.1, fill_mode="reflect"),
            keras.layers.RandomContrast(0.15),
            keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
        ])

        def augment(img, y):
            # random JPEG quality / flip applied on all classes: reduces trivial source-specific compression cues
            img = tf.cond(tf.random.uniform([]) < 0.5, lambda: tf.image.random_jpeg_quality(img, 50, 100), lambda: img)
            img = tf.cast(img, tf.float32)
            img = tf.image.random_flip_left_right(img)
            img = aug(img, training=True)
            return tf.clip_by_value(img, 0.0, 255.0), y

        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda img, y: (tf.cast(img, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
