"""Program 2 — Hugging Face Hub, Convolution & Max-Pooling in NumPy, and a Basic CNN for CIFAR-10

Script version of the notebook in this folder. Run: python Program2_HuggingFace_NumPyConv_CNN.py
Figures and tables are written to ./outputs/ (set QUICK_RUN = True for a fast test run)."""


import matplotlib
matplotlib.use("Agg")          # save figures to files instead of opening windows


# Install first:  pip install -q -U datasets huggingface_hub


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
CNN_EPOCHS = 2 if QUICK_RUN else 25
BATCH = 128


from huggingface_hub import HfApi, ModelCard, DatasetCard, ModelCardData

api = HfApi()

def top(iterable_fn, **kw):
    """List the most-downloaded repos (works on old and new huggingface_hub versions)."""
    try:
        items = list(iterable_fn(sort="downloads", direction=-1, **kw))
    except TypeError:                                  # newer versions removed `direction`
        items = list(iterable_fn(sort="downloads", **kw))
    return sorted(items, key=lambda m: m.downloads or 0, reverse=True)

models = top(api.list_models, pipeline_tag="image-classification", limit=8)
print(pd.DataFrame([{"model id": m.id, "downloads": m.downloads, "likes": m.likes,
               "library": getattr(m, "library_name", None)} for m in models]))


# Inspect one model repository in detail
MODEL_ID = "google/vit-base-patch16-224"
info = api.model_info(MODEL_ID)
print("Model     :", info.id)
print("Task      :", info.pipeline_tag)
print("Downloads :", info.downloads, "| Likes:", info.likes)
print("Tags      :", (info.tags or [])[:12])


card = ModelCard.load(MODEL_ID)
print("=== YAML metadata ===")
for k, v in card.data.to_dict().items():
    print(f"{k:12s}: {v}")
print("\n=== First part of the card text ===")
print(card.text[:1500])
print("\nSection headings:", [line.strip() for line in card.text.splitlines() if line.startswith("#")][:15])


datasets_found = top(api.list_datasets, search="cifar10", limit=8)
print(pd.DataFrame([{"dataset id": d.id, "downloads": d.downloads, "likes": d.likes} for d in datasets_found]))

DATASET_ID = "uoft-cs/cifar10"
dcard = DatasetCard.load(DATASET_ID)
print("Dataset card metadata keys:", list(dcard.data.to_dict().keys())[:15])
print(dcard.text[:800])


from datasets import load_dataset

hf_ds = load_dataset(DATASET_ID)
print(hf_ds)
print("Features:", hf_ds["train"].features)
label_feature = hf_ds["train"].features["label"]
class_names = label_feature.names
print("Classes:", class_names)
print("First example:", hf_ds["train"][0])

def to_numpy(split):
    x = np.stack([np.array(img.convert("RGB")) for img in split["img"]]).astype("uint8")
    y = np.array(split["label"], dtype="int64")
    return x, y

x_train_full, y_train_full = to_numpy(hf_ds["train"])
x_test, y_test = to_numpy(hf_ds["test"])
print("NumPy arrays:", x_train_full.shape, y_train_full.shape, x_test.shape, y_test.shape)

plt.figure(figsize=(12, 2.6))
for c in range(10):
    plt.subplot(1, 10, c + 1)
    plt.imshow(x_train_full[np.where(y_train_full == c)[0][0]])
    plt.title(class_names[c], fontsize=8); plt.axis("off")
savefig("p2_cifar_samples.png")


def out_size(n, k, s=1, p=0):
    return (n + 2 * p - k) // s + 1

def pad_hw(x, p):
    """Zero-pad height and width of an (H, W, C) array."""
    return np.pad(x, ((p, p), (p, p), (0, 0))) if p > 0 else x

def conv2d_loops(x, w, b=None, stride=1, padding=0):
    """Readable version. x: (H, W, C_in), w: (k, k, C_in, C_out) -> (H_out, W_out, C_out)."""
    k, _, c_in, c_out = w.shape
    xp = pad_hw(x, padding)
    h_out, w_out = out_size(x.shape[0], k, stride, padding), out_size(x.shape[1], k, stride, padding)
    out = np.zeros((h_out, w_out, c_out))
    for i in range(h_out):
        for j in range(w_out):
            window = xp[i * stride:i * stride + k, j * stride:j * stride + k, :]          # (k, k, C_in)
            for c in range(c_out):
                out[i, j, c] = np.sum(window * w[:, :, :, c])
    if b is not None:
        out += b
    return out

def conv2d(x, w, b=None, stride=1, padding=0):
    """Fast vectorised version using sliding windows (same result as conv2d_loops)."""
    k = w.shape[0]
    xp = pad_hw(x, padding)
    windows = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(0, 1))     # (H', W', C_in, k, k)
    windows = windows[::stride, ::stride]
    out = np.einsum("hwcij,ijco->hwo", windows, w)
    return out + b if b is not None else out

def maxpool2d(x, size=2, stride=2):
    windows = np.lib.stride_tricks.sliding_window_view(x, (size, size), axis=(0, 1))[::stride, ::stride]
    return windows.max(axis=(-2, -1))

def avgpool2d(x, size=2, stride=2):
    windows = np.lib.stride_tricks.sliding_window_view(x, (size, size), axis=(0, 1))[::stride, ::stride]
    return windows.mean(axis=(-2, -1))


# Correctness check against TensorFlow on random data
rng = np.random.default_rng(SEED)
x = rng.normal(size=(12, 12, 3))
w = rng.normal(size=(3, 3, 3, 4))
b = rng.normal(size=4)

checks = []
for stride, padding in [(1, 0), (1, 1), (2, 0), (2, 1)]:
    mine_loop = conv2d_loops(x, w, b, stride, padding)
    mine_fast = conv2d(x, w, b, stride, padding)
    tf_out = tf.nn.conv2d(pad_hw(x, padding)[None], w, strides=stride, padding="VALID")[0].numpy() + b
    checks.append({"op": "conv2d", "stride": stride, "padding": padding, "output shape": mine_fast.shape,
                   "max |loop - TF|": np.abs(mine_loop - tf_out).max(), "max |fast - TF|": np.abs(mine_fast - tf_out).max()})
mp = maxpool2d(x, 2, 2)
tf_mp = tf.nn.max_pool2d(x[None], 2, 2, "VALID")[0].numpy()
checks.append({"op": "maxpool 2x2/2", "stride": 2, "padding": 0, "output shape": mp.shape,
               "max |loop - TF|": np.nan, "max |fast - TF|": np.abs(mp - tf_mp).max()})
print(pd.DataFrame(checks))

img_gray = x_train_full[7].mean(axis=2, keepdims=True) / 255.0          # one CIFAR image, 32x32x1
t0 = time.time(); conv2d_loops(img_gray, rng.normal(size=(3, 3, 1, 8))); t_loop = time.time() - t0
t0 = time.time(); conv2d(img_gray, rng.normal(size=(3, 3, 1, 8))); t_fast = time.time() - t0
print(f"32x32 image, 8 filters: loops {t_loop*1000:.1f} ms vs vectorised {t_fast*1000:.2f} ms ({t_loop / max(t_fast, 1e-9):.0f}x faster)")


KERNELS = {
    "identity":   np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float),
    "sobel x":    np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    "sobel y":    np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float),
    "laplacian":  np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float),
    "sharpen":    np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "box blur 3": np.ones((3, 3)) / 9,
}
as_filter = lambda k2d: k2d[:, :, None, None]          # (k, k) -> (k, k, 1, 1)

img_idx = int(np.where(y_train_full == class_names.index("horse"))[0][0])
img = x_train_full[img_idx].mean(axis=2, keepdims=True) / 255.0

plt.figure(figsize=(14, 2.6))
for i, (name, k2d) in enumerate(KERNELS.items()):
    out = conv2d(img, as_filter(k2d), padding=1)[:, :, 0]
    plt.subplot(1, len(KERNELS), i + 1); plt.imshow(out, cmap="gray"); plt.title(name); plt.axis("off")
savefig("p2_kernels.png")


# Kernel size: bigger kernels see a bigger neighbourhood (more blur, smaller "valid" output)
plt.figure(figsize=(13, 2.8))
for i, k in enumerate([1, 3, 5, 9, 15]):
    out = conv2d(img, as_filter(np.ones((k, k)) / k**2), padding=0)[:, :, 0]
    plt.subplot(1, 5, i + 1); plt.imshow(out, cmap="gray"); plt.title(f"k={k}, p=0 -> {out.shape[0]}x{out.shape[1]}"); plt.axis("off")
plt.suptitle("Kernel size (box blur, no padding)")
savefig("p2_kernel_size.png")

# Stride: larger strides skip positions and down-sample the output
plt.figure(figsize=(13, 2.8))
for i, s in enumerate([1, 2, 3, 4]):
    out = conv2d(img, as_filter(KERNELS["sobel x"]), stride=s, padding=1)[:, :, 0]
    plt.subplot(1, 4, i + 1); plt.imshow(np.abs(out), cmap="gray"); plt.title(f"stride={s} -> {out.shape[0]}x{out.shape[1]}"); plt.axis("off")
plt.suptitle("Stride (Sobel-x, padding 1)")
savefig("p2_stride.png")

# Padding: "valid" (p=0) shrinks the image, "same" (p=(k-1)/2) keeps the size, larger p adds a border
plt.figure(figsize=(13, 2.8))
for i, p in enumerate([0, 1, 2, 4]):
    out = conv2d(img, as_filter(KERNELS["laplacian"]), padding=p)[:, :, 0]
    plt.subplot(1, 4, i + 1); plt.imshow(np.abs(out), cmap="gray"); plt.title(f"padding={p} -> {out.shape[0]}x{out.shape[1]}"); plt.axis("off")
plt.suptitle("Padding (Laplacian 3x3, stride 1)")
savefig("p2_padding.png")

# Max-pooling vs average-pooling
edges = np.abs(conv2d(img, as_filter(KERNELS["sobel x"]), padding=1))
plt.figure(figsize=(13, 2.8))
views = [("edges 32x32", edges[:, :, 0]), ("max-pool 2/2", maxpool2d(edges)[:, :, 0]),
         ("max-pool 3/2", maxpool2d(edges, 3, 2)[:, :, 0]), ("avg-pool 2/2", avgpool2d(edges)[:, :, 0]),
         ("max-pool 2/2 twice", maxpool2d(maxpool2d(edges))[:, :, 0])]
for i, (t, v) in enumerate(views):
    plt.subplot(1, 5, i + 1); plt.imshow(v, cmap="gray"); plt.title(f"{t}\n{v.shape[0]}x{v.shape[1]}", fontsize=9); plt.axis("off")
savefig("p2_pooling.png")


# Output-size table for a 32x32 input, checked against our NumPy implementation
rows = []
for k in [3, 5, 7]:
    for s in [1, 2]:
        for p in [0, (k - 1) // 2]:
            actual = conv2d(img, as_filter(np.ones((k, k))), stride=s, padding=p).shape[0]
            rows.append({"kernel": k, "stride": s, "padding": p, "formula (32+2p-k)//s+1": out_size(32, k, s, p),
                         "NumPy output": actual, "params per filter (1 channel)": k * k + 1})
size_table = pd.DataFrame(rows)
size_table.to_csv(os.path.join(OUT, "p2_output_sizes.csv"), index=False)
print(size_table)


# Multi-channel convolution: an RGB image with 6 random 3x3x3 filters -> 6 feature maps, then max-pool
rgb = x_train_full[img_idx] / 255.0
filters = rng.normal(size=(3, 3, 3, 6))
fmap = np.maximum(conv2d(rgb, filters, padding=1), 0)          # conv + ReLU
pooled = maxpool2d(fmap)
print("RGB input", rgb.shape, "-> conv (6 filters, same padding)", fmap.shape, "-> max-pool", pooled.shape)
plt.figure(figsize=(13, 2.6))
plt.subplot(1, 7, 1); plt.imshow(rgb); plt.title("input"); plt.axis("off")
for c in range(6):
    plt.subplot(1, 7, c + 2); plt.imshow(pooled[:, :, c], cmap="viridis"); plt.title(f"map {c}"); plt.axis("off")
savefig("p2_multichannel.png")


x_train_all = x_train_full.astype("float32") / 255.0
x_test_f = x_test.astype("float32") / 255.0
n_val = 5000 if len(x_train_all) > 20000 else len(x_train_all) // 10
x_tr, y_tr = x_train_all[:-n_val], y_train_full[:-n_val]
x_val, y_val = x_train_all[-n_val:], y_train_full[-n_val:]
print("train", x_tr.shape, "val", x_val.shape, "test", x_test_f.shape)

def build_basic_cnn():
    return keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ], name="basic_cifar10_cnn")

cnn = build_basic_cnn()
cnn.summary()


cnn.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
             keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
t0 = time.time()
history = cnn.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=CNN_EPOCHS, batch_size=BATCH,
                  callbacks=callbacks, verbose=2)
train_time = time.time() - t0
test_loss, test_acc = cnn.evaluate(x_test_f, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f} | test loss: {test_loss:.4f} | training time: {train_time:.0f}s")


fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="validation")
ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="validation")
ax[1].set(title="Accuracy", xlabel="epoch"); ax[1].legend()
savefig("p2_cnn_curves.png")

from sklearn.metrics import confusion_matrix, classification_report
y_pred = cnn.predict(x_test_f, verbose=0).argmax(axis=1)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(10), class_names, rotation=45, ha="right"); plt.yticks(range(10), class_names)
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"CIFAR-10 confusion matrix (test acc {test_acc:.3f})")
savefig("p2_confusion_matrix.png")
print(classification_report(y_test, y_pred, target_names=class_names, digits=3))


# Some test predictions (green = correct, red = wrong)
plt.figure(figsize=(12, 5))
for i, idx in enumerate(np.random.default_rng(1).choice(len(x_test_f), 18, replace=False)):
    plt.subplot(3, 6, i + 1); plt.imshow(x_test[idx]); plt.axis("off")
    ok = y_pred[idx] == y_test[idx]
    plt.title(f"pred: {class_names[y_pred[idx]]}\ntrue: {class_names[y_test[idx]]}", fontsize=8, color="green" if ok else "red")
savefig("p2_predictions.png")


card_data = ModelCardData(
    language="en", license="mit", library_name="keras", tags=["image-classification", "cifar10", "cnn", "lab-program"],
    datasets=[DATASET_ID], metrics=["accuracy"],
    model_name="basic-cifar10-cnn",
)
content = f"""---
{card_data.to_yaml()}
---

# Basic CIFAR-10 CNN (Deep Learning Lab – Program 2)

## Model description
A small convolutional network (4 conv layers, 2 max-pool layers, 1 hidden dense layer, {cnn.count_params():,} parameters)
trained from scratch on 32x32 RGB images.

## Intended uses & limitations
Educational demo of a basic CNN. Not suitable for real-world deployment: low resolution, 10 fixed classes,
accuracy well below state of the art, untested on images outside CIFAR-10's distribution.

## Training data
`{DATASET_ID}` from the Hugging Face Hub: {len(x_tr)} training and {len(x_val)} validation images.

## Training procedure
Adam (lr 1e-3, halved on plateau), batch size {BATCH}, up to {CNN_EPOCHS} epochs with early stopping, dropout 0.25/0.5.

## Evaluation results
| split | accuracy | loss |
|---|---|---|
| test (10,000 images) | {test_acc:.4f} | {test_loss:.4f} |

## Bias, risks and limitations
CIFAR-10 has small, low-resolution images collected from the web; errors concentrate on visually similar classes
(cat/dog, automobile/truck). Predictions should not be trusted for decisions.
"""
my_card = ModelCard(content)
my_card.save(os.path.join(OUT, "MODEL_CARD.md"))
cnn.save(os.path.join(OUT, "basic_cifar10_cnn.keras"))
print(my_card.content[:1200])

# Optional: publish to your own Hub account
# from huggingface_hub import login, upload_file; login()
# my_card.push_to_hub("<your-username>/basic-cifar10-cnn")
