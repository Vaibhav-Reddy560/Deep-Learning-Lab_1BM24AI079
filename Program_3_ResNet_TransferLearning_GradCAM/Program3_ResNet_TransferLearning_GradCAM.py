"""Program 3 — Residual CNNs, Batch Normalization, Augmentation, Transfer Learning, Feature Maps and Grad-CAM

Script version of the notebook in this folder. Run: python Program3_ResNet_TransferLearning_GradCAM.py
Figures and tables are written to ./outputs/ (set QUICK_RUN = True for a fast test run)."""


import matplotlib
matplotlib.use("Agg")          # save figures to files instead of opening windows


import os, time, random, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
SEED = 42
keras.utils.set_random_seed(SEED)          # seeds Python, NumPy and TensorFlow together
pd.set_option("display.width", 140)
plt.rcParams["figure.dpi"] = 110

OUT = "outputs"                             # every figure / table is also saved here for screenshots
os.makedirs(OUT, exist_ok=True)

def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.show()

print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
print("GPU:", tf.config.list_physical_devices("GPU") or "none (CPU only - enable a GPU runtime in Colab)")


QUICK_RUN = False
N_TRAIN     = 3000 if QUICK_RUN else 20000    # CIFAR-10 subset for Part 1
EPOCHS_CNN  = 2    if QUICK_RUN else 25
N_TL_TRAIN  = 1000 if QUICK_RUN else 5000     # subset for transfer learning (Part 2)
N_TL_TEST   = 500  if QUICK_RUN else 2000
EPOCHS_HEAD = 1    if QUICK_RUN else 6        # stage 1: train new head on frozen base
EPOCHS_FT   = 1    if QUICK_RUN else 6        # stage 2: frozen vs partially fine-tuned
IMG_SIZE    = 128                              # MobileNetV2 input size used in Part 2
BATCH = 128


(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_train_full, y_test = y_train_full.ravel(), y_test.ravel()
class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

rng = np.random.default_rng(SEED)
perm = rng.permutation(len(x_train_full))
n_val = 5000 if len(x_train_full) >= N_TRAIN + 5000 else len(x_train_full) // 10
tr_idx, val_idx = perm[:N_TRAIN], perm[-n_val:]
x_tr, y_tr = x_train_full[tr_idx].astype("float32") / 255.0, y_train_full[tr_idx]
x_val, y_val = x_train_full[val_idx].astype("float32") / 255.0, y_train_full[val_idx]
x_te = x_test.astype("float32") / 255.0
print("train", x_tr.shape, "| val", x_val.shape, "| test", x_te.shape)


augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
    layers.RandomZoom(0.1, fill_mode="reflect"),
    layers.RandomContrast(0.1),
], name="augmentation")

# What augmentation does to one image
sample = x_tr[:1]
plt.figure(figsize=(12, 2.4))
plt.subplot(1, 7, 1); plt.imshow(sample[0]); plt.title("original"); plt.axis("off")
for i in range(6):
    plt.subplot(1, 7, i + 2); plt.imshow(np.clip(augmentation(sample, training=True)[0], 0, 1)); plt.title(f"augmented {i+1}"); plt.axis("off")
savefig("p3_augmentation_examples.png")


def conv_bn(x, filters, stride, use_bn, name):
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=not use_bn,
                      kernel_initializer="he_normal", kernel_regularizer=keras.regularizers.l2(1e-4), name=name + "_conv")(x)
    if use_bn:
        x = layers.BatchNormalization(name=name + "_bn")(x)
    return x

def block(x, filters, stride, residual, use_bn, name):
    y = conv_bn(x, filters, stride, use_bn, name + "_a")
    y = layers.ReLU(name=name + "_a_relu")(y)
    y = conv_bn(y, filters, 1, use_bn, name + "_b")
    if residual:
        shortcut = x
        if stride != 1 or x.shape[-1] != filters:            # projection shortcut when the shape changes
            shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=not use_bn, name=name + "_proj")(x)
            if use_bn:
                shortcut = layers.BatchNormalization(name=name + "_proj_bn")(shortcut)
        y = layers.Add(name=name + "_add")([y, shortcut])
    return layers.ReLU(name=name + "_out")(y)

def build_cnn(residual, use_bn, augment, blocks_per_stage=3, widths=(32, 64, 128)):
    inputs = keras.Input(shape=(32, 32, 3))
    x = augmentation(inputs) if augment else inputs
    x = conv_bn(x, widths[0], 1, use_bn, "stem")
    x = layers.ReLU(name="stem_relu")(x)
    for s, filters in enumerate(widths):
        for b in range(blocks_per_stage):
            stride = 2 if (s > 0 and b == 0) else 1
            x = block(x, filters, stride, residual, use_bn, name=f"stage{s+1}_block{b+1}")
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    name = ("ResNet20" if residual else "Plain20") + ("_BN" if use_bn else "") + ("_Aug" if augment else "")
    return keras.Model(inputs, outputs, name=name)

build_cnn(residual=True, use_bn=True, augment=False).summary(line_length=110, expand_nested=False)


RUNS = {
    "Plain-20":             dict(residual=False, use_bn=False, augment=False),
    "Plain-20 + BN":        dict(residual=False, use_bn=True,  augment=False),
    "ResNet-20":            dict(residual=True,  use_bn=False, augment=False),
    "ResNet-20 + BN":       dict(residual=True,  use_bn=True,  augment=False),
    "ResNet-20 + BN + Aug": dict(residual=True,  use_bn=True,  augment=True),
}
cnn_hist, cnn_rows, cnn_models = {}, [], {}
for name, cfg in RUNS.items():
    keras.utils.set_random_seed(SEED)
    model = build_cnn(**cfg)
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=EPOCHS_CNN, batch_size=BATCH, verbose=0)
    secs = time.time() - t0
    test_acc = model.evaluate(x_te, y_test, verbose=0)[1]
    cnn_hist[name], cnn_models[name] = h.history, model
    cnn_rows.append({"model": name, "params": model.count_params(), "final train acc": h.history["accuracy"][-1],
                     "best val acc": max(h.history["val_accuracy"]), "test acc": test_acc,
                     "train-val gap": h.history["accuracy"][-1] - h.history["val_accuracy"][-1], "time (s)": secs})
    print(f"{name:22s} test acc {test_acc:.4f}  ({secs:.0f}s)")

cnn_table = pd.DataFrame(cnn_rows).round(4)
cnn_table.to_csv(os.path.join(OUT, "p3_plain_vs_residual.csv"), index=False)
print(cnn_table)


fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
for name, h in cnn_hist.items():
    ls = "--" if name.startswith("Plain") else "-"
    ax[0].plot(h["loss"], ls, label=name); ax[1].plot(h["accuracy"], ls, label=name); ax[2].plot(h["val_accuracy"], ls, label=name)
ax[0].set(title="Training loss", xlabel="epoch"); ax[1].set(title="Training accuracy", xlabel="epoch")
ax[2].set(title="Validation accuracy", xlabel="epoch"); ax[2].legend(fontsize=8)
savefig("p3_plain_vs_residual_curves.png")

cnn_table.set_index("model")[["final train acc", "best val acc", "test acc"]].plot.barh(figsize=(9, 4))
plt.xlim(0, 1); plt.title("Plain vs residual CNN, BN and augmentation")
savefig("p3_plain_vs_residual_bar.png")


tl_idx = rng.permutation(len(x_train_full))[:N_TL_TRAIN + 1000]
x_tl_tr, y_tl_tr = x_train_full[tl_idx[:N_TL_TRAIN]], y_train_full[tl_idx[:N_TL_TRAIN]]
x_tl_val, y_tl_val = x_train_full[tl_idx[N_TL_TRAIN:]], y_train_full[tl_idx[N_TL_TRAIN:]]
x_tl_te, y_tl_te = x_test[:N_TL_TEST], y_test[:N_TL_TEST]
preprocess = keras.applications.mobilenet_v2.preprocess_input

def make_ds(x, y, training):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=SEED)
    def prep(img, label):
        img = tf.image.resize(tf.cast(img, tf.float32), (IMG_SIZE, IMG_SIZE))
        if training:
            img = tf.image.random_flip_left_right(img)
        return preprocess(img), label
    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(tf.data.AUTOTUNE)

ds_tl_tr, ds_tl_val, ds_tl_te = make_ds(x_tl_tr, y_tl_tr, True), make_ds(x_tl_val, y_tl_val, False), make_ds(x_tl_te, y_tl_te, False)
print(f"transfer-learning subset: {len(x_tl_tr)} train / {len(x_tl_val)} val / {len(x_tl_te)} test images at {IMG_SIZE}x{IMG_SIZE}")

def build_transfer_model():
    base = keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(0.2, name="head_dropout")(x)
    outputs = layers.Dense(10, activation="softmax", name="head_dense")(x)
    model = keras.Model(base.input, outputs, name="mobilenetv2_cifar10")   # flat model: base layers are directly accessible
    return model, [l for l in model.layers if l.name not in ("gap", "head_dropout", "head_dense")]

def set_trainable(base_layers, fine_tune_from=None):
    """Freeze everything, or unfreeze from the layer named `fine_tune_from` onwards (BatchNorm stays frozen)."""
    unfreeze = False
    for layer in base_layers:
        if fine_tune_from is not None and layer.name.startswith(fine_tune_from):
            unfreeze = True
        layer.trainable = unfreeze and not isinstance(layer, layers.BatchNormalization)

def trainable_count(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


# Stage 1: train only the new head on the frozen base
keras.utils.set_random_seed(SEED)
tl_model, base_layers = build_transfer_model()
set_trainable(base_layers, None)
tl_model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
print("Base layers:", len(base_layers), "| total params:", tl_model.count_params(), "| trainable:", trainable_count(tl_model))
t0 = time.time()
h_head = tl_model.fit(ds_tl_tr, validation_data=ds_tl_val, epochs=EPOCHS_HEAD, verbose=2)
stage1_time = time.time() - t0
stage1_weights = os.path.join(OUT, "p3_stage1.weights.h5")
tl_model.save_weights(stage1_weights)
print("Stage 1 test accuracy:", round(tl_model.evaluate(ds_tl_te, verbose=0)[1], 4))


tl_results, tl_hist, tl_models = [], {}, {}
for option, fine_tune_from, lr in [("A: frozen feature extraction", None, 1e-3),
                                   ("B: partial fine-tuning (block_13+)", "block_13", 1e-4)]:
    keras.utils.set_random_seed(SEED)
    model, base_layers = build_transfer_model()
    model.load_weights(stage1_weights)                     # both options start from the same stage-1 model
    set_trainable(base_layers, fine_tune_from)
    model.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(ds_tl_tr, validation_data=ds_tl_val, epochs=EPOCHS_FT, verbose=2)
    secs = time.time() - t0
    tl_hist[option], tl_models[option] = h.history, model
    tl_results.append({"option": option, "trainable params": trainable_count(model), "learning rate": lr,
                       "train acc": h.history["accuracy"][-1], "val acc": h.history["val_accuracy"][-1],
                       "test acc": model.evaluate(ds_tl_te, verbose=0)[1], "stage-2 time (s)": secs})

tl_table = pd.DataFrame(tl_results).round(4)
tl_table.to_csv(os.path.join(OUT, "p3_transfer_learning.csv"), index=False)
print(tl_table)


fig, ax = plt.subplots(1, 2, figsize=(12, 4))
e1 = len(h_head.history["val_accuracy"])
for option, h in tl_hist.items():
    ax[0].plot(range(1, e1 + 1), h_head.history["val_accuracy"], "k-o", ms=3)
    ax[0].plot(range(e1 + 1, e1 + len(h["val_accuracy"]) + 1), h["val_accuracy"], "-o", ms=3, label=option)
    ax[1].plot(range(e1 + 1, e1 + len(h["loss"]) + 1), h["loss"], "-o", ms=3, label=option)
ax[0].axvline(e1 + 0.5, color="gray", ls=":"); ax[0].text(1, ax[0].get_ylim()[0], " stage 1 (head only)", fontsize=8)
ax[0].set(title="Validation accuracy", xlabel="epoch"); ax[0].legend(fontsize=8)
ax[1].set(title="Stage-2 training loss", xlabel="epoch"); ax[1].legend(fontsize=8)
savefig("p3_transfer_learning_curves.png")


best_name = cnn_table.sort_values("test acc", ascending=False).iloc[0]["model"]
best_resnet = cnn_models["ResNet-20 + BN + Aug"] if "ResNet-20 + BN + Aug" in cnn_models else cnn_models[best_name]
taps = ["stem_relu", "stage1_block3_out", "stage2_block3_out", "stage3_block3_out"]
feature_model = keras.Model(best_resnet.input, [best_resnet.get_layer(t).output for t in taps])

img_i = int(np.where(y_test == class_names.index("horse"))[0][0])
feats = feature_model(x_te[img_i:img_i + 1], training=False)
fig = plt.figure(figsize=(16, 9))
plt.subplot(len(taps), 17, 1); plt.imshow(x_test[img_i]); plt.axis("off"); plt.title("input", fontsize=8)
for r, (tap, fmap) in enumerate(zip(taps, feats)):
    fmap = fmap.numpy()[0]
    order = np.argsort(fmap.mean(axis=(0, 1)))[::-1][:16]           # 16 most active channels
    for c, ch in enumerate(order):
        plt.subplot(len(taps), 17, r * 17 + c + 2); plt.imshow(fmap[:, :, ch], cmap="viridis"); plt.axis("off")
        if c == 0:
            plt.title(f"{tap} {fmap.shape[0]}x{fmap.shape[1]}x{fmap.shape[2]}", fontsize=8, loc="left")
plt.suptitle(f"Feature maps of {best_resnet.name} for a '{class_names[y_test[img_i]]}' image")
savefig("p3_feature_maps.png")


gc_model = tl_models["B: partial fine-tuning (block_13+)"]
GC_LAYER = "block_13_expand_relu"
grad_model = keras.Model(gc_model.input, [gc_model.get_layer(GC_LAYER).output, gc_model.output])

def grad_cam(image_uint8, class_index=None):
    x = preprocess(tf.image.resize(tf.cast(image_uint8[None], tf.float32), (IMG_SIZE, IMG_SIZE)))
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]
    grads = tape.gradient(score, conv_out)                      # d score / d feature maps
    weights = tf.reduce_mean(grads, axis=(1, 2))                 # alpha_k: one weight per channel
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights[0], axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (32, 32), method="bilinear")[:, :, 0].numpy()
    return cam, class_index, float(preds[0, class_index])

idxs = [int(np.where(y_tl_te == c)[0][0]) for c in range(10) if np.any(y_tl_te == c)][:8]
fig = plt.figure(figsize=(16, 6.5))
for i, idx in enumerate(idxs):
    cam, pred, prob = grad_cam(x_tl_te[idx])
    plt.subplot(3, 8, i + 1); plt.imshow(x_tl_te[idx]); plt.axis("off"); plt.title(f"true: {class_names[y_tl_te[idx]]}", fontsize=8)
    plt.subplot(3, 8, i + 9); plt.imshow(cam, cmap="jet"); plt.axis("off"); plt.title("Grad-CAM", fontsize=8)
    plt.subplot(3, 8, i + 17); plt.imshow(x_tl_te[idx]); plt.imshow(cam, cmap="jet", alpha=0.45); plt.axis("off")
    plt.title(f"pred: {class_names[pred]} ({prob:.2f})", fontsize=8, color="green" if pred == y_tl_te[idx] else "red")
savefig("p3_gradcam.png")


# Grad-CAM for the predicted class vs another class on the same image: the map changes with the question asked
idx = idxs[0]
plt.figure(figsize=(12, 2.8))
plt.subplot(1, 5, 1); plt.imshow(x_tl_te[idx]); plt.axis("off"); plt.title("image")
for j, c in enumerate([None, 0, 3, 7]):
    cam, ci, p = grad_cam(x_tl_te[idx], c)
    plt.subplot(1, 5, j + 2); plt.imshow(x_tl_te[idx]); plt.imshow(cam, cmap="jet", alpha=0.45); plt.axis("off")
    plt.title(("predicted: " if c is None else "class: ") + f"{class_names[ci]} ({p:.2f})", fontsize=8)
savefig("p3_gradcam_per_class.png")


print("Part 1 - plain vs residual CNNs"); print(cnn_table.to_string(index=False))
print("\nPart 2 - transfer learning"); print(tl_table.to_string(index=False))
print("\nSaved files:", sorted(os.listdir(OUT)))
