"""Program 6 — SimpleRNN vs LSTM vs GRU, Vanishing/Exploding Gradients and Clipping, Stacked/Bidirectional Sentiment Classifier with Masking

Script version of the notebook in this folder. Run: python Program6_RNN_LSTM_GRU_Sentiment.py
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
SEQ_LENS    = [10, 25] if QUICK_RUN else [10, 25, 50, 100]
N_MEM_TRAIN = 2000 if QUICK_RUN else 10000
EPOCHS_MEM  = 2    if QUICK_RUN else 25
VOCAB_MEM   = 8                                  # symbols used in the exploding-gradient demo (Part 3)
UNITS = 64
CLIP_STEPS  = 30   if QUICK_RUN else 300
EPOCHS_SENT = 1    if QUICK_RUN else 4
MAXLEN, NUM_WORDS = 200, 10000


def make_adding_data(n, T, seed):
    r = np.random.default_rng(seed)
    values = r.random((n, T)).astype("float32")
    markers = np.zeros((n, T), "float32")
    a, b = r.integers(0, T // 2, n), r.integers(T // 2, T, n)          # one marker in each half
    markers[np.arange(n), a] = 1; markers[np.arange(n), b] = 1
    X = np.stack([values, markers], axis=-1)                             # (n, T, 2)
    y = values[np.arange(n), a] + values[np.arange(n), b]
    return X, y.astype("float32")

def build_rnn(cell, T, units=UNITS):
    Cell = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[cell]
    return keras.Sequential([keras.Input((T, 2)), Cell(units, name="recurrent"), layers.Dense(1)], name=f"{cell}_T{T}")

X_demo, y_demo = make_adding_data(1, 10, seed=0)
print("example (T=10)")
print(" values :", X_demo[0, :, 0].round(2))
print(" markers:", X_demo[0, :, 1])
print(" target :", y_demo[0].round(3))

mem_rows, mem_hist, mem_models = [], {}, {}
for T in SEQ_LENS:
    Xtr, ytr = make_adding_data(N_MEM_TRAIN, T, seed=1)
    Xte, yte = make_adding_data(2000, T, seed=2)
    for cell in ["SimpleRNN", "LSTM", "GRU"]:
        keras.utils.set_random_seed(SEED)
        model = build_rnn(cell, T)
        model.compile(keras.optimizers.Adam(3e-3, clipnorm=1.0), "mse")
        t0 = time.time()
        h = model.fit(Xtr, ytr, validation_split=0.1, epochs=EPOCHS_MEM, batch_size=128, verbose=0)
        secs = time.time() - t0
        pred = model.predict(Xte, verbose=0).ravel()
        mse, acc = float(np.mean((pred - yte) ** 2)), float(np.mean(np.abs(pred - yte) < 0.04))
        mem_hist[(cell, T)], mem_models[(cell, T)] = h.history, model
        mem_rows.append({"cell": cell, "T": T, "params": model.count_params(), "test MSE": mse,
                         "accuracy (|err|<0.04)": acc, "train time (s)": secs, "time / epoch (s)": secs / EPOCHS_MEM})
        print(f"T={T:4d} {cell:9s} test MSE {mse:.4f} | accuracy {acc:.3f}  ({secs:.0f}s)")

mem_table = pd.DataFrame(mem_rows).round(4)
mem_table.to_csv(os.path.join(OUT, "p6_memory_task.csv"), index=False)
print("Baseline MSE (always predict 1.0):", round(float(np.mean((1 - yte) ** 2)), 4))
print(mem_table.pivot(index="T", columns="cell", values="test MSE"))


fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for cell in ["SimpleRNN", "LSTM", "GRU"]:
    sub = mem_table[mem_table.cell == cell]
    ax[0].plot(sub["T"], sub["test MSE"], "-o", label=cell)
ax[0].axhline(0.167, color="gray", ls=":", label="no memory (predict 1.0)")
ax[0].set(title="Adding problem: test MSE vs sequence length", xlabel="T (sequence length)", ylabel="test MSE (log)", yscale="log"); ax[0].legend()
T_show = SEQ_LENS[-1]
for cell in ["SimpleRNN", "LSTM", "GRU"]:
    ax[1].plot(mem_hist[(cell, T_show)]["val_loss"], label=cell)
ax[1].axhline(0.167, color="gray", ls=":")
ax[1].set(title=f"Validation MSE during training (T={T_show})", xlabel="epoch", yscale="log"); ax[1].legend()
savefig("p6_memory_task.png")
print(mem_table[mem_table["T"] == T_show][["cell", "params", "time / epoch (s)"]].to_string(index=False))


T = SEQ_LENS[-1]
Xg, yg = make_adding_data(256, T, seed=3)
Xg = tf.constant(Xg)

def input_gradient_norms(model):
    with tf.GradientTape() as tape:
        tape.watch(Xg)
        loss = tf.reduce_mean(tf.square(model(Xg, training=False)[:, 0] - yg))
    g = tape.gradient(loss, Xg)                                  # (B, T, V)
    return tf.reduce_mean(tf.norm(g, axis=-1), axis=0).numpy()  # average over batch -> (T,)

fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for cell in ["SimpleRNN", "LSTM", "GRU"]:
    keras.utils.set_random_seed(SEED)
    ax[0].semilogy(range(1, T + 1), input_gradient_norms(build_rnn(cell, T)), label=cell)
    ax[1].semilogy(range(1, T + 1), input_gradient_norms(mem_models[(cell, T)]), label=cell)
ax[0].set(title=f"At initialization (T={T})", xlabel="input time step t", ylabel="||dL/dx_t||  (log)")
ax[1].set(title=f"After training on the adding problem (T={T})", xlabel="input time step t")
ax[0].legend(); ax[1].legend()
savefig("p6_vanishing_gradients.png")


T_EXP = 50
def make_recall_data(n, T, seed):
    r = np.random.default_rng(seed)
    tokens = r.integers(0, VOCAB_MEM, size=(n, T))
    return np.eye(VOCAB_MEM, dtype="float32")[tokens], tokens[:, 0]      # one-hot inputs, label = first symbol
Xe, ye = make_recall_data(4096, T_EXP, seed=4)
ds_exp = tf.data.Dataset.from_tensor_slices((Xe, ye)).shuffle(4096, seed=SEED).batch(64).repeat()

def build_exploding_rnn():
    return keras.Sequential([
        keras.Input((T_EXP, VOCAB_MEM)),
        layers.SimpleRNN(UNITS, activation="linear", recurrent_initializer=keras.initializers.Orthogonal(gain=1.2, seed=SEED)),
        layers.Dense(VOCAB_MEM)])                                  # logits

loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def train_custom(clip_norm, steps=CLIP_STEPS, lr=0.01):
    keras.utils.set_random_seed(SEED)
    model = build_exploding_rnn()
    opt = keras.optimizers.SGD(lr)
    log = {"loss": [], "grad_norm": []}
    for step, (xb, yb) in enumerate(ds_exp.take(steps)):
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, model(xb, training=True))
        grads = tape.gradient(loss, model.trainable_variables)
        gnorm = tf.linalg.global_norm(grads)
        if clip_norm is not None:
            grads, _ = tf.clip_by_global_norm(grads, clip_norm)    # rescale so the total norm <= clip_norm
        opt.apply_gradients(zip(grads, model.trainable_variables))
        log["loss"].append(float(loss)); log["grad_norm"].append(float(gnorm))
    return log

no_clip, with_clip = train_custom(None), train_custom(1.0)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for log, label in [(no_clip, "no clipping"), (with_clip, "clip global norm 1.0")]:
    ax[0].semilogy(np.nan_to_num(log["grad_norm"], nan=1e30, posinf=1e30), label=label)
    ax[1].plot(np.nan_to_num(log["loss"], nan=np.nan, posinf=np.nan), label=label)
ax[0].set(title="Gradient norm before clipping (log)", xlabel="step"); ax[0].legend()
ax[1].set(title="Training loss, log scale (gaps = NaN / inf)", xlabel="step", yscale="log"); ax[1].legend()
savefig("p6_exploding_gradients_clipping.png")
first_nan = next((i for i, l in enumerate(no_clip["loss"]) if not np.isfinite(l)), None)
print("Initial gradient norm:", f"{no_clip['grad_norm'][0]:.3e}")
print("Without clipping: loss became NaN/inf at step", first_nan, "| final loss", no_clip["loss"][-1])
print("With clipping   : final loss", round(with_clip["loss"][-1], 4), "| loss stayed finite:", bool(np.all(np.isfinite(with_clip["loss"]))))


(xs_tr, ys_tr), (xs_te, ys_te) = keras.datasets.imdb.load_data(num_words=NUM_WORDS)
pad = keras.utils.pad_sequences
xs_tr = pad(xs_tr, maxlen=MAXLEN, padding="post", truncating="post")
xs_te = pad(xs_te, maxlen=MAXLEN, padding="post", truncating="post")
print("train", xs_tr.shape, "test", xs_te.shape, "| share of padded positions:", round(float((xs_tr == 0).mean()), 3))
print("example (first 20 ids / last 10 ids):", xs_tr[0][:20], "...", xs_tr[0][-10:])

def build_sentiment(kind, mask=True, units=UNITS):
    inputs = keras.Input((MAXLEN,), dtype="int32")
    x = layers.Embedding(NUM_WORDS, 64, mask_zero=mask)(inputs)
    if kind == "SimpleRNN":
        x = layers.SimpleRNN(units)(x)
    elif kind == "LSTM":
        x = layers.LSTM(units)(x)
    elif kind == "GRU":
        x = layers.GRU(units)(x)
    elif kind == "Stacked LSTM x2":
        x = layers.LSTM(units, return_sequences=True)(x)       # passes the whole sequence (and mask) to the next layer
        x = layers.LSTM(units)(x)
    elif kind == "Bidirectional LSTM":
        x = layers.Bidirectional(layers.LSTM(units))(x)
    elif kind == "Bidirectional GRU":
        x = layers.Bidirectional(layers.GRU(units))(x)
    elif kind == "Stacked Bidirectional LSTM x2":
        x = layers.Bidirectional(layers.LSTM(units, return_sequences=True))(x)
        x = layers.Bidirectional(layers.LSTM(units))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name=kind.replace(" ", "_"))

SENT_RUNS = [("SimpleRNN", True), ("LSTM", False), ("LSTM", True), ("GRU", True), ("Stacked LSTM x2", True),
             ("Bidirectional LSTM", True), ("Bidirectional GRU", True), ("Stacked Bidirectional LSTM x2", True)]
sent_rows, sent_hist = [], {}
for kind, mask in SENT_RUNS:
    keras.utils.set_random_seed(SEED)
    model = build_sentiment(kind, mask)
    model.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(xs_tr, ys_tr, validation_split=0.2, epochs=EPOCHS_SENT, batch_size=128, verbose=0)
    secs = time.time() - t0
    name = f"{kind} ({'masked' if mask else 'NO mask'})"
    sent_hist[name] = h.history
    sent_rows.append({"model": name, "params": model.count_params(), "train time (s)": secs,
                      "time / epoch (s)": secs / EPOCHS_SENT, "best val acc": max(h.history["val_accuracy"]),
                      "test acc": model.evaluate(xs_te, ys_te, verbose=0, batch_size=512)[1]})
    print(f"{name:42s} test acc {sent_rows[-1]['test acc']:.4f} | {secs:.0f}s")

sent_table = pd.DataFrame(sent_rows).round(4)
sent_table.to_csv(os.path.join(OUT, "p6_sentiment.csv"), index=False)
print(sent_table)


fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
ax[0].barh(sent_table["model"], sent_table["test acc"]); ax[0].set(title="Test accuracy", xlim=(0.4, 1))
ax[1].barh(sent_table["model"], sent_table["params"] / 1e3); ax[1].set(title="Parameters (thousands)")
ax[2].barh(sent_table["model"], sent_table["time / epoch (s)"]); ax[2].set(title="Training time per epoch (s)")
for a in ax[1:]:
    a.set_yticklabels([])
savefig("p6_sentiment_comparison.png")

plt.figure(figsize=(8, 4))
for name, h in sent_hist.items():
    plt.plot(range(1, len(h["val_accuracy"]) + 1), h["val_accuracy"], "-o", ms=3, label=name)
plt.title("Validation accuracy per epoch"); plt.xlabel("epoch"); plt.legend(fontsize=7)
savefig("p6_sentiment_curves.png")


print("Part 1 - adding problem (test MSE; 0.167 = no memory)")
print(mem_table.pivot(index="T", columns="cell", values="test MSE").to_string())
print("\nParameters per recurrent model:", mem_table.drop_duplicates("cell").set_index("cell")["params"].to_dict())
print("\nPart 4 - sentiment")
print(sent_table.to_string(index=False))
