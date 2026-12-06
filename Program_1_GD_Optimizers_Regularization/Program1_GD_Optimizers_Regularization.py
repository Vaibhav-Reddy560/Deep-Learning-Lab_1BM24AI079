"""Program 1 — Gradient Descent Variants, Optimizers, Regularization and Residual MLPs

Script version of the notebook in this folder. Run: python Program1_GD_Optimizers_Regularization.py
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


# ---------------- Configuration ----------------
QUICK_RUN = False          # True = tiny settings to check the notebook runs end to end

N_TRAIN    = 2000  if QUICK_RUN else 12000   # Fashion-MNIST training subset (Parts 2 and 4)
N_VAL      = 500   if QUICK_RUN else 3000
N_SMALL    = 1000                             # "small dataset" for Part 1 and overfitting study
GD_EPOCHS  = 3     if QUICK_RUN else 30       # Part 1
EPOCHS_OPT = 2     if QUICK_RUN else 15       # Part 2
EPOCHS_REG = 3     if QUICK_RUN else 60       # Part 3
EPOCHS_RES = 2     if QUICK_RUN else 20       # Part 4
BATCH = 64


(x_full, y_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

x_full = x_full.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

rng = np.random.default_rng(SEED)
perm = rng.permutation(len(x_full))
x_tr,  y_tr  = x_full[perm[:N_TRAIN]], y_full[perm[:N_TRAIN]]
x_val, y_val = x_full[perm[N_TRAIN:N_TRAIN + N_VAL]], y_full[perm[N_TRAIN:N_TRAIN + N_VAL]]

print("Full train:", x_full.shape, "| test:", x_test.shape)
print("Subset train:", x_tr.shape, "| validation:", x_val.shape)
print("Class counts in subset:", np.bincount(y_tr, minlength=10))

plt.figure(figsize=(10, 2.4))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_tr[np.where(y_tr == i)[0][0]], cmap="gray")
    plt.title(class_names[i], fontsize=7); plt.axis("off")
savefig("p1_samples.png")


Xs, ys   = x_tr[:N_SMALL].reshape(N_SMALL, -1), y_tr[:N_SMALL]
Xsv, ysv = x_val[:500].reshape(-1, 784), y_val[:500]

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def loss_and_grad(W, b, X, y):
    """Mean cross-entropy loss and its gradients for softmax regression."""
    n = X.shape[0]
    p = softmax(X @ W + b)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    p[np.arange(n), y] -= 1.0            # dL/dz = p - onehot(y)
    p /= n
    return loss, X.T @ p, p.sum(axis=0)

def accuracy(W, b, X, y):
    return float(((X @ W + b).argmax(axis=1) == y).mean())

def gradient_descent(batch_size, lr, epochs, seed=SEED):
    rng = np.random.default_rng(seed)
    W, b = np.zeros((784, 10)), np.zeros(10)
    hist = {"epoch_loss": [], "step_loss": [], "updates": 0}
    t0 = time.time()
    for ep in range(epochs):
        order = rng.permutation(len(Xs))                 # reshuffle every epoch
        for start in range(0, len(Xs), batch_size):
            idx = order[start:start + batch_size]
            loss, gW, gb = loss_and_grad(W, b, Xs[idx], ys[idx])
            W -= lr * gW
            b -= lr * gb
            hist["step_loss"].append(loss)
            hist["updates"] += 1
        hist["epoch_loss"].append(loss_and_grad(W, b, Xs, ys)[0])   # loss on the whole small set
    hist["time"] = time.time() - t0
    hist["train_acc"], hist["val_acc"] = accuracy(W, b, Xs, ys), accuracy(W, b, Xsv, ysv)
    return hist

gd_variants = {                     # name: (batch size, learning rate)
    "Batch GD (B=1000)":     (N_SMALL, 0.1),     # 0.5 diverges on Fashion-MNIST
    "Stochastic GD (B=1)":   (1,       0.005),
    "Mini-batch GD (B=32)":  (32,      0.05),
}
gd_results = {name: gradient_descent(bs, lr, GD_EPOCHS) for name, (bs, lr) in gd_variants.items()}

gd_table = pd.DataFrame([{
    "variant": name, "batch size": gd_variants[name][0], "learning rate": gd_variants[name][1],
    "updates/epoch": h["updates"] // GD_EPOCHS, "total updates": h["updates"],
    "time (s)": round(h["time"], 2), "final loss": round(h["epoch_loss"][-1], 4),
    "train acc": round(h["train_acc"], 4), "val acc": round(h["val_acc"], 4)}
    for name, h in gd_results.items()])
gd_table.to_csv(os.path.join(OUT, "p1_gd_variants.csv"), index=False)
print(gd_table)


fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for name, h in gd_results.items():
    ax[0].plot(range(1, GD_EPOCHS + 1), h["epoch_loss"], marker="o", ms=3, label=name)
ax[0].set(title="Loss on the full small set after each epoch", xlabel="epoch", ylabel="cross-entropy"); ax[0].legend()

for name, h in gd_results.items():
    ax[1].plot(h["step_loss"][:300], lw=1, label=name)
ax[1].set(title="Loss of the batch used at each update (first 300 updates)", xlabel="update", ylabel="batch loss"); ax[1].legend()

for name, h in gd_results.items():
    steps = np.arange(1, GD_EPOCHS + 1) * (h["updates"] // GD_EPOCHS)
    ax[2].plot(steps, h["epoch_loss"], marker="o", ms=3, label=name)
ax[2].set(title="Loss vs number of parameter updates", xlabel="updates (log scale)", ylabel="cross-entropy", xscale="log"); ax[2].legend()
savefig("p1_gd_variants.png")


def build_mlp(hidden=(256, 128), dropout=0.0, l2=0.0, augment=False, name="mlp"):
    reg = keras.regularizers.l2(l2) if l2 else None
    inputs = keras.Input(shape=(28, 28))
    x = inputs
    if augment:                                   # active only during training
        x = layers.Reshape((28, 28, 1))(x)
        x = layers.RandomTranslation(0.1, 0.1, fill_mode="constant")(x)
        x = layers.RandomRotation(0.05, fill_mode="constant")(x)
        x = layers.RandomZoom(0.1, fill_mode="constant")(x)
        x = layers.RandomFlip("horizontal")(x)
    x = layers.Flatten()(x)
    for units in hidden:
        x = layers.Dense(units, activation="relu", kernel_regularizer=reg)(x)
        if dropout:
            x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)

steps_per_epoch = int(np.ceil(N_TRAIN / BATCH))

def make_lr(base_lr, schedule):
    if schedule == "constant":
        return base_lr
    return keras.optimizers.schedules.CosineDecay(base_lr, decay_steps=EPOCHS_OPT * steps_per_epoch, alpha=0.01)

OPTIMIZERS = {   # name: (factory, base learning rate)
    "SGD":          (lambda lr: keras.optimizers.SGD(lr),                               0.05),
    "SGD+Momentum": (lambda lr: keras.optimizers.SGD(lr, momentum=0.9),                 0.01),
    "Nesterov":     (lambda lr: keras.optimizers.SGD(lr, momentum=0.9, nesterov=True), 0.01),
    "Adagrad":      (lambda lr: keras.optimizers.Adagrad(lr),                           0.05),
    "RMSprop":      (lambda lr: keras.optimizers.RMSprop(lr),                           1e-3),
    "Adam":         (lambda lr: keras.optimizers.Adam(lr),                              1e-3),
}

# Show what the two schedules look like
lrs = [make_lr(1.0, "cosine")(s).numpy() for s in range(EPOCHS_OPT * steps_per_epoch)]
plt.figure(figsize=(6, 3))
plt.plot(np.ones_like(lrs), label="constant"); plt.plot(lrs, label="cosine decay")
plt.title("Learning-rate multiplier over training"); plt.xlabel("step"); plt.legend()
savefig("p1_lr_schedules.png")


opt_hist, opt_rows = {}, []
for opt_name, (factory, base_lr) in OPTIMIZERS.items():
    for schedule in ["constant", "cosine"]:
        keras.utils.set_random_seed(SEED)                       # identical init for every run
        model = build_mlp()
        model.compile(optimizer=factory(make_lr(base_lr, schedule)),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t0 = time.time()
        h = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=EPOCHS_OPT,
                      batch_size=BATCH, verbose=0)
        secs = time.time() - t0
        opt_hist[(opt_name, schedule)] = h.history
        opt_rows.append({"optimizer": opt_name, "lr schedule": schedule, "base lr": base_lr,
                         "train acc": h.history["accuracy"][-1], "val acc": h.history["val_accuracy"][-1],
                         "best val acc": max(h.history["val_accuracy"]), "val loss": h.history["val_loss"][-1],
                         "time (s)": secs})
        print(f"{opt_name:13s} | {schedule:8s} | val acc {h.history['val_accuracy'][-1]:.4f} | {secs:5.1f}s")

opt_table = pd.DataFrame(opt_rows).round(4)
opt_table.to_csv(os.path.join(OUT, "p1_optimizers.csv"), index=False)
print(opt_table.sort_values("val acc", ascending=False))


fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
for ax, opt_name in zip(axes.ravel(), OPTIMIZERS):
    for schedule, style in [("constant", "-"), ("cosine", "--")]:
        h = opt_hist[(opt_name, schedule)]
        ax.plot(h["val_accuracy"], style, label=f"val - {schedule}")
        ax.plot(h["accuracy"], style, alpha=0.4, label=f"train - {schedule}")
    ax.set_title(opt_name); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
axes[0, 0].set_ylabel("accuracy"); axes[1, 0].set_ylabel("accuracy"); axes[0, 0].legend(fontsize=8)
savefig("p1_optimizer_curves.png")

pivot = opt_table.pivot(index="optimizer", columns="lr schedule", values="val acc").loc[list(OPTIMIZERS)]
pivot.plot.bar(figsize=(9, 3.5), rot=0, ylim=(max(0, pivot.values.min() - 0.05), 1))
plt.title("Final validation accuracy: constant vs cosine-decay learning rate"); plt.ylabel("val accuracy")
savefig("p1_optimizer_bar.png")


x_small, y_small = x_tr[:N_SMALL], y_tr[:N_SMALL]
BIG = (512, 512, 256)
early_stop = lambda: keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

reg_configs = {
    "Baseline (no regularization)": dict(),
    "Dropout 0.4":                  dict(dropout=0.4),
    "L2 1e-4":                      dict(l2=1e-4),
    "Data augmentation":            dict(augment=True),
    "Early stopping":               dict(early=True),
    "Combined (all four)":          dict(dropout=0.4, l2=1e-4, augment=True, early=True),
}

reg_hist, reg_rows = {}, []
for name, cfg in reg_configs.items():
    keras.utils.set_random_seed(SEED)
    model = build_mlp(BIG, dropout=cfg.get("dropout", 0), l2=cfg.get("l2", 0), augment=cfg.get("augment", False))
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [early_stop()] if cfg.get("early") else []
    h = model.fit(x_small, y_small, validation_data=(x_val, y_val), epochs=EPOCHS_REG,
                  batch_size=BATCH, callbacks=callbacks, verbose=0)
    # evaluate train accuracy without dropout/augmentation (inference mode)
    train_acc = model.evaluate(x_small, y_small, verbose=0)[1]
    val_acc = model.evaluate(x_val, y_val, verbose=0)[1]
    test_acc = model.evaluate(x_test, y_test, verbose=0)[1]
    reg_hist[name] = h.history
    reg_rows.append({"run": name, "epochs run": len(h.history["loss"]), "train acc": train_acc,
                     "val acc": val_acc, "test acc": test_acc, "gap (train - val)": train_acc - val_acc,
                     "min val loss": min(h.history["val_loss"])})
    print(f"{name:30s} train {train_acc:.3f} | val {val_acc:.3f} | test {test_acc:.3f} | epochs {len(h.history['loss'])}")

reg_table = pd.DataFrame(reg_rows).round(4)
reg_table.to_csv(os.path.join(OUT, "p1_regularization.csv"), index=False)
print(reg_table)


fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, (name, h) in zip(axes.ravel(), reg_hist.items()):
    ax.plot(h["loss"], label="train loss"); ax.plot(h["val_loss"], label="val loss")
    ax.set_title(name); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    ax.set_ylim(0, max(2.0, min(4, max(h["val_loss"]))))
axes[0, 0].legend()
savefig("p1_regularization_curves.png")

reg_table.set_index("run")[["train acc", "val acc", "test acc"]].plot.barh(figsize=(9, 4))
plt.title("Effect of regularization (1,000 training images)"); plt.xlabel("accuracy"); plt.xlim(0.5, 1.0)
savefig("p1_regularization_bar.png")


def build_block_mlp(n_blocks, residual, width=128, use_norm=True):
    init = keras.initializers.HeNormal(seed=SEED)
    inputs = keras.Input(shape=(28, 28))
    x = layers.Flatten()(inputs)
    x = layers.Dense(width, activation="relu", kernel_initializer=init, name="input_proj")(x)
    for i in range(n_blocks):
        h = layers.LayerNormalization(name=f"b{i}_norm")(x) if use_norm else x
        y = layers.Dense(width, activation="relu", kernel_initializer=init, name=f"b{i}_dense1")(h)
        y = layers.Dense(width, kernel_initializer=init, name=f"b{i}_dense2")(y)
        x = layers.Add(name=f"b{i}_skip")([x, y]) if residual else y      # the ONLY difference
    if use_norm:
        x = layers.LayerNormalization(name="final_norm")(x)
    x = layers.ReLU()(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=("residual" if residual else "plain") + f"_{n_blocks}blocks")

def init_loss_and_grad(model):
    """Initial loss and size of the gradient reaching the first Dense layer on one batch."""
    with tf.GradientTape() as tape:
        preds = model(x_tr[:256], training=True)
        loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y_tr[:256], preds))
    kernel = model.get_layer("input_proj").kernel
    return float(loss), float(tf.norm(tape.gradient(loss, kernel)))

res_hist, res_rows = {}, []
for n_blocks in [2, 10]:
    for residual in [False, True]:
        keras.utils.set_random_seed(SEED)
        model = build_block_mlp(n_blocks, residual)
        l0, g0 = init_loss_and_grad(model)
        model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
        t0 = time.time()
        h = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=EPOCHS_RES, batch_size=BATCH, verbose=0)
        name = f"{'Residual' if residual else 'Plain'} MLP, {2 * n_blocks + 1} hidden layers"
        res_hist[name] = h.history
        res_rows.append({"model": name, "params": model.count_params(), "initial loss": l0, "first-layer grad norm @init": g0,
                         "final train loss": h.history["loss"][-1],
                         "train acc": h.history["accuracy"][-1], "val acc": h.history["val_accuracy"][-1],
                         "test acc": model.evaluate(x_test, y_test, verbose=0)[1], "time (s)": time.time() - t0})
        print(res_rows[-1]["model"], "-> val acc", round(res_rows[-1]["val acc"], 4))

res_table = pd.DataFrame(res_rows).round(4)
res_table.to_csv(os.path.join(OUT, "p1_plain_vs_residual.csv"), index=False)
print(res_table)


fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for name, h in res_hist.items():
    style = "--" if name.startswith("Plain") else "-"
    ax[0].plot(h["loss"], style, label=name)
    ax[1].plot(h["val_accuracy"], style, label=name)
ax[0].set(title="Training loss", xlabel="epoch", yscale="log"); ax[0].legend(fontsize=8)
ax[1].set(title="Validation accuracy", xlabel="epoch"); ax[1].legend(fontsize=8)
savefig("p1_plain_vs_residual.png")


print("Part 1 - gradient descent variants"); print(gd_table.to_string(index=False), "\n")
print("Part 2 - best optimizer/schedule:"); print(opt_table.sort_values("val acc", ascending=False).head(3).to_string(index=False), "\n")
print("Part 3 - regularization"); print(reg_table.to_string(index=False), "\n")
print("Part 4 - plain vs residual"); print(res_table.to_string(index=False))
print("\nSaved files:", sorted(os.listdir(OUT)))
