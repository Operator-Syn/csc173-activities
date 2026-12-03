"""Regenerate the six reference loss curves used by section 5b of the CSC173 notebook.

The activity notebook ships a ``@@GALLERY@@`` placeholder where six reference
training/validation loss plots belong. This script trains those six recipes with
the same protocol the notebook uses (same seed, split, augmentation and warmup)
and writes the 2x3 gallery figure plus the raw histories.

The six recipes, as the notebook's table describes them:

    A  stage 1, then top 30 layers, Adam 1e-5
    B  stage 1, then all layers,   Adam 1e-5
    C  stage 1, then all layers,   Adam 1e-3
    D  stage 1, then top 30 layers, SGD + momentum 1e-5
    E  like A, but only 10 training photos per class
    F  no pretrained weights, all layers, Adam 1e-3, 10 epochs

Outputs (both under ``runs/gallery/``, which Git ignores):

    gallery.png     the 2x3 figure, plots numbered in a shuffled order
    histories.json  per-recipe loss curves and the plot -> recipe mapping

Usage (from the repository root, so the CUDA kernel setup already applies):

    uv run --frozen python scripts/with_cuda.py python scripts/gallery.py
"""

from __future__ import annotations

import json
import pathlib
import tarfile
import time

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
DATA_DIR = NOTEBOOKS / "flower_photos"
WARMUP_FILE = NOTEBOOKS / "warmup.weights.h5"
OUT_DIR = ROOT / "runs" / "gallery"

DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
SEED = 173
SHUFFLE_SEED = 20  # fixes the plot order, so regenerating does not reshuffle the gallery
IMG_SIZE = (160, 160)
BATCH = 32
WARMUP_EPOCHS = 5
FT_EPOCHS = 5
AUTOTUNE = tf.data.AUTOTUNE


def load_dataset():
    """Return (paths, labels, class_names, train_idx, val_idx) for the flowers data.

    Downloads and extracts the archive next to the notebook when it is missing,
    then indexes every JPEG by class. The split is the notebook's: 15 % validation,
    15 % test, stratified, with the same seed, so index positions match a notebook
    run and ``warmup.weights.h5`` stays valid here.

    Returns:
        paths: absolute image paths, shape (N,)
        labels: integer class per path, shape (N,)
        class_names: sorted directory names, one per class
        train_idx, val_idx: index arrays into ``paths``
    """
    if not DATA_DIR.exists():
        archive = keras.utils.get_file("flower_photos.tgz", origin=DATASET_URL)
        with tarfile.open(archive) as tar:
            tar.extractall(NOTEBOOKS)

    class_names = sorted(d.name for d in DATA_DIR.iterdir() if d.is_dir())
    paths, labels = [], []
    for c, name in enumerate(class_names):
        files = sorted((DATA_DIR / name).glob("*.jpg"))
        paths += [str(f) for f in files]
        labels += [c] * len(files)
    paths, labels = np.array(paths), np.array(labels)

    train_idx, val_idx, _ = stratified_split(labels)
    return paths, labels, class_names, train_idx, val_idx


def stratified_split(labels, val_frac=0.15, test_frac=0.15, seed=SEED):
    """Split indices per class into (train, val, test) with the notebook's exact recipe.

    Algorithm:
        1. For each class, shuffle its indices with a seeded RNG.
        2. Take round(val_frac * n) for validation and the next round(test_frac * n)
           for test; everything left becomes training.
        3. Concatenate the per-class slices, then shuffle each split once more.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val, n_test = int(round(val_frac * len(idx))), int(round(test_frac * len(idx)))
        val_idx.append(idx[:n_val])
        test_idx.append(idx[n_val : n_val + n_test])
        train_idx.append(idx[n_val + n_test :])
    out = [np.concatenate(s) for s in (train_idx, val_idx, test_idx)]
    for s in out:
        rng.shuffle(s)
    return out


def load_image(path, label):
    """Decode one JPEG, resize it to IMG_SIZE, and keep it as uint8 for a small cache."""
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(img, tf.uint8), label


def make_ds(paths, labels, idx, shuffle=False):
    """Batch pipeline over ``idx``: decode, cache, optionally shuffle, rescale to float32."""
    ds = tf.data.Dataset.from_tensor_slices((paths[idx], labels[idx]))
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(len(idx), seed=SEED)
    return ds.batch(BATCH).map(lambda x, y: (tf.cast(x, tf.float32), y)).prefetch(AUTOTUNE)


def augment_layer():
    """Return the notebook's augmentation stack, as a fresh layer object."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )


def build_model(num_classes, pretrained=True):
    """Return (model, base) for MobileNetV2 at IMG_SIZE, frozen, with the notebook's head.

    ``pretrained=False`` gives the same architecture with random weights, which is
    recipe F. The base is called with ``training=False`` for the pretrained case so
    its BatchNorm statistics stay frozen even after layers are unfrozen; a from-scratch
    network gets ``training=None`` so its statistics can learn.
    """
    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    base.trainable = False
    inputs = keras.Input(IMG_SIZE + (3,))
    x = augment_layer()(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = base(x, training=False if pretrained else None)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def set_fine_tune(base, n_unfrozen=None):
    """Make the last ``n_unfrozen`` base layers trainable and freeze the rest.

    ``None`` unfreezes the whole base; ``0`` keeps it fully frozen.
    """
    base.trainable = True
    n = len(base.layers) if n_unfrozen is None else n_unfrozen
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= len(base.layers) - n


def make_optimizer(kind: str, lr: float):
    """Return the optimizer the recipe names: Adam at ``lr``, or SGD with momentum 0.9."""
    return keras.optimizers.Adam(lr) if kind == "adam" else keras.optimizers.SGD(lr, momentum=0.9)


def train_warmup(num_classes, train_ds, val_ds):
    """Run stage 1 (frozen base, new head) and save its weights.

    Returns the stage-1 history. Its curves are the first five epochs of every
    fine-tuned gallery plot, so all six plots share one stage-1 prefix.
    """
    keras.utils.set_random_seed(SEED)
    model, _ = build_model(num_classes)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=val_ds, epochs=WARMUP_EPOCHS, verbose=2).history
    model.save_weights(WARMUP_FILE)
    return history


def train_recipe(name, spec, num_classes, train_ds, val_ds, warmup_history, few_ds):
    """Train one gallery recipe and return its history joined to the stage-1 prefix.

    Algorithm:
        1. Build a fresh pretrained model (or an untrained one, for F) and, when the
           recipe starts from stage 1, load the saved warmup weights.
        2. Unfreeze the layers the recipe names and recompile, so the trainable flags
           take effect.
        3. Fit for the recipe's epoch budget; for E, fit on the 10-per-class dataset.
        4. Join stage 1 and stage 2 curves, matching the notebook's own plots. F has
           no stage 1, so its history stands alone.
    """
    keras.utils.set_random_seed(SEED)
    model, base = build_model(num_classes, pretrained=spec["pretrained"])
    if spec["pretrained"]:
        model.load_weights(WARMUP_FILE)
    set_fine_tune(base, spec["unfreeze"])
    model.compile(
        optimizer=make_optimizer(spec["optimizer"], spec["lr"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    fit_ds = few_ds if spec.get("few") else train_ds
    t0 = time.time()
    history = model.fit(fit_ds, validation_data=val_ds, epochs=spec["epochs"], verbose=2).history
    print(f"  {name}: {time.time() - t0:.0f} s, final val loss {history['val_loss'][-1]:.3f}")

    if spec["pretrained"]:
        joined = {k: list(warmup_history[k]) + list(history[k]) for k in warmup_history}
        return joined
    return history


def plot_gallery(histories, order, path):
    """Draw the 2x3 gallery: solid training loss, dashed validation loss, dotted boundary.

    ``order`` maps plot number (1-based) to recipe key. Titles carry only the plot
    number, because the exercise is to identify the recipe from the curve shape.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, recipe in zip(axes.ravel(), order):
        h = histories[recipe]
        epochs = np.arange(1, len(h["loss"]) + 1)
        ax.plot(epochs, h["loss"], color="tab:blue", label="training loss")
        ax.plot(epochs, h["val_loss"], "--", color="tab:orange", label="validation loss")
        ax.axvline(WARMUP_EPOCHS + 0.5, color="k", ls=":", lw=1)
        ax.set_title(f"Plot {order.index(recipe) + 1}", fontsize=11)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Reference recipes A–F in random order · dotted line = start of stage 2 "
        "(a marker only for the from-scratch run)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    print("GPU:", tf.config.list_physical_devices("GPU") or "none (this will be slow)")
    paths, labels, class_names, train_idx, val_idx = load_dataset()
    num_classes = len(class_names)
    print(f"classes: {class_names} · train {len(train_idx)} · val {len(val_idx)}")

    train_ds = make_ds(paths, labels, train_idx, shuffle=True)
    val_ds = make_ds(paths, labels, val_idx)

    # 10 training photos per class, drawn the same way the notebook draws its few-shot subset.
    rng = np.random.default_rng(SEED)
    y_tr = labels[train_idx]
    few = np.concatenate([rng.choice(np.where(y_tr == c)[0], 10, replace=False) for c in range(num_classes)])

    print("stage 1 (5 epochs, frozen base) ...")
    warmup_history = train_warmup(num_classes, train_ds, val_ds)
    few_ds = make_ds(paths, labels, train_idx[few], shuffle=True)

    recipes = {
        "A": dict(pretrained=True, unfreeze=30, optimizer="adam", lr=1e-5, epochs=FT_EPOCHS),
        "B": dict(pretrained=True, unfreeze=None, optimizer="adam", lr=1e-5, epochs=FT_EPOCHS),
        "C": dict(pretrained=True, unfreeze=None, optimizer="adam", lr=1e-3, epochs=FT_EPOCHS),
        "D": dict(pretrained=True, unfreeze=30, optimizer="sgd", lr=1e-5, epochs=FT_EPOCHS),
        "E": dict(pretrained=True, unfreeze=30, optimizer="adam", lr=1e-5, epochs=FT_EPOCHS, few=True),
        "F": dict(pretrained=False, unfreeze=None, optimizer="adam", lr=1e-3, epochs=10),
    }

    histories = {}
    for name, spec in recipes.items():
        print(f"recipe {name}: unfreeze={spec['unfreeze']} {spec['optimizer']} lr={spec['lr']:g} "
              f"{spec['epochs']} epochs{' (10 photos/class)' if spec.get('few') else ''}")
        histories[name] = train_recipe(name, spec, num_classes, train_ds, val_ds, warmup_history, few_ds)

    order = list(recipes)
    np.random.default_rng(SHUFFLE_SEED).shuffle(order)
    plot_gallery(histories, order, OUT_DIR / "gallery.png")

    (OUT_DIR / "histories.json").write_text(
        json.dumps(
            {
                "plot_order": order,
                "recipes": recipes,
                "histories": {k: {m: [float(v) for v in vals] for m, vals in h.items()} for k, h in histories.items()},
            },
            indent=2,
        )
    )
    print(f"plot order: {order}")
    print(f"wrote {OUT_DIR / 'gallery.png'} and {OUT_DIR / 'histories.json'}")


if __name__ == "__main__":
    main()
