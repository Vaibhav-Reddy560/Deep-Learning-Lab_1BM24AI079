"""Program 4 — Multi-kernel 1D CNN for AG News vs a Mean-pooled Embedding Baseline, with a Char–Word Fusion Extension and Ablation

Script version of the notebook in this folder. Run: python Program4_TextCNN_AGNews.py
Figures and tables are written to ./outputs/ (set QUICK_RUN = True for a fast test run)."""


import matplotlib
matplotlib.use("Agg")          # save figures to files instead of opening windows


# Install first:  pip install -q -U datasets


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
N_TRAIN   = 8000 if QUICK_RUN else 60000   # AG News training subset (of 120,000)
N_VAL     = 2000 if QUICK_RUN else 5000
EPOCHS    = 2    if QUICK_RUN else 6
BATCH     = 128
MAX_WORDS, WORD_LEN = 30000, 64             # word vocabulary size, words per article
CHAR_LEN = 256                              # characters per article
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3]         # fraction of words hit by a spelling error at test time


from datasets import load_dataset
ag = load_dataset("fancyzhx/ag_news")
class_names = ag["train"].features["label"].names
print(ag); print("classes:", class_names)

rng = np.random.default_rng(SEED)
perm = rng.permutation(len(ag["train"]))
train_text = np.array(ag["train"]["text"], dtype=object)
train_y = np.array(ag["train"]["label"])
x_tr_txt, y_tr = train_text[perm[:N_TRAIN]], train_y[perm[:N_TRAIN]]
x_val_txt, y_val = train_text[perm[N_TRAIN:N_TRAIN + N_VAL]], train_y[perm[N_TRAIN:N_TRAIN + N_VAL]]
x_te_txt, y_te = np.array(ag["test"]["text"], dtype=object), np.array(ag["test"]["label"])
print(f"train {len(x_tr_txt)} | val {len(x_val_txt)} | test {len(x_te_txt)}")
print("class counts (train):", np.bincount(y_tr))
print("example:", class_names[y_tr[0]], "|", x_tr_txt[0][:200])
lens = [len(t.split()) for t in x_tr_txt[:5000]]
print(f"words per article: mean {np.mean(lens):.1f}, 95th percentile {np.percentile(lens, 95):.0f}")


# ---- Spelling-noise generator (used to test robustness) ----
LETTERS = "abcdefghijklmnopqrstuvwxyz"
def misspell(word, r):
    if len(word) < 4 or not word.isalpha():
        return word
    i = r.integers(1, len(word) - 1)
    op = r.integers(4)
    if op == 0: return word[:i] + word[i + 1] + word[i] + word[i + 2:]          # swap neighbours
    if op == 1: return word[:i] + word[i + 1:]                                  # delete a letter
    if op == 2: return word[:i] + r.choice(list(LETTERS)) + word[i:]            # insert a letter
    return word[:i] + r.choice(list(LETTERS)) + word[i + 1:]                    # substitute a letter

def add_noise(texts, p, seed=0):
    r = np.random.default_rng(seed)
    return np.array([" ".join(misspell(w, r) if r.random() < p else w for w in t.split()) for t in texts], dtype=object)

print(add_noise([x_te_txt[0]], 0.3)[0][:200])


# ---- Word and character vectorizers ----
word_vec = layers.TextVectorization(max_tokens=MAX_WORDS, output_sequence_length=WORD_LEN,
                                    standardize="lower_and_strip_punctuation")
char_vec = layers.TextVectorization(split="character", output_sequence_length=CHAR_LEN, standardize="lower")
word_vec.adapt(tf.constant(x_tr_txt.astype(str)), batch_size=1024)
char_vec.adapt(tf.constant(x_tr_txt.astype(str)), batch_size=1024)
WORD_VOCAB, CHAR_VOCAB = word_vec.vocabulary_size(), char_vec.vocabulary_size()
print("word vocab:", WORD_VOCAB, "| char vocab:", CHAR_VOCAB)

def encode(texts):
    t = tf.constant(np.asarray(texts).astype(str))
    return {"words": word_vec(t).numpy(), "chars": char_vec(t).numpy()}

X_tr, X_val, X_te = encode(x_tr_txt), encode(x_val_txt), encode(x_te_txt)
X_te_noisy = {p: (X_te if p == 0 else encode(add_noise(x_te_txt, p, seed=123))) for p in NOISE_LEVELS}
oov = {p: float((X_te_noisy[p]["words"] == 1).sum() / max(1, (X_te_noisy[p]["words"] > 0).sum())) for p in NOISE_LEVELS}
print("out-of-vocabulary word rate in test set by noise level:", {p: round(v, 3) for p, v in oov.items()})


# ---- Models ----
EMB = 128

def word_input():
    return keras.Input(shape=(WORD_LEN,), dtype="int64", name="words")

def char_input():
    return keras.Input(shape=(CHAR_LEN,), dtype="int64", name="chars")

def word_cnn_features(words, kernel_sizes=(2, 3, 4, 5), filters=128, prefix="w"):
    """Multi-kernel 1D CNN: parallel convolutions of different widths (n-gram detectors) + global max-pooling."""
    x = layers.Embedding(WORD_VOCAB, EMB, name=f"{prefix}_embedding")(words)
    x = layers.SpatialDropout1D(0.2)(x)
    pooled = []
    for k in kernel_sizes:
        c = layers.Conv1D(filters, k, activation="relu", padding="same", name=f"{prefix}_conv_k{k}")(x)
        pooled.append(layers.GlobalMaxPooling1D(name=f"{prefix}_maxpool_k{k}")(c))
    return layers.Concatenate(name=f"{prefix}_features")(pooled) if len(pooled) > 1 else pooled[0]

def char_cnn_features(chars, filters=128):
    """Character CNN: sees sub-word pieces, so a misspelled word still shares most of its character n-grams."""
    x = layers.Embedding(CHAR_VOCAB, 32, name="c_embedding")(chars)
    x = layers.Conv1D(filters, 5, activation="relu", padding="same", name="c_conv1")(x)
    x = layers.MaxPooling1D(3)(x)
    x = layers.Conv1D(filters, 3, activation="relu", padding="same", name="c_conv2")(x)
    x = layers.MaxPooling1D(3)(x)
    x = layers.Conv1D(filters * 2, 3, activation="relu", padding="same", name="c_conv3")(x)
    return layers.GlobalMaxPooling1D(name="c_features")(x)

def classifier(features, inputs, name):
    x = layers.Dropout(0.5)(features)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(4, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)

def build_baseline():
    """Mean-pooled embedding baseline: average of word vectors (padding is masked out)."""
    w = word_input()
    x = layers.Embedding(WORD_VOCAB, EMB, mask_zero=True)(w)
    x = layers.GlobalAveragePooling1D()(x)
    return classifier(x, w, "baseline_mean_embedding")

def build_word_cnn(kernel_sizes=(2, 3, 4, 5), filters=128, name="word_multikernel_cnn"):
    w = word_input()
    return classifier(word_cnn_features(w, kernel_sizes, filters), w, name)

def build_char_cnn():
    c = char_input()
    return classifier(char_cnn_features(c), c, "char_cnn_only")

def build_fusion(gated=True):
    """EXTENSION: fuse word-level and character-level features.
    gated=True : g = sigmoid(W[w;c]) decides per dimension how much to trust word vs char features,
                 fused = g * w' + (1 - g) * c'
    gated=False: plain concatenation [w'; c'] (ablation)"""
    w, c = word_input(), char_input()
    wf = layers.Dense(256, activation="relu", name="word_proj")(word_cnn_features(w))
    cf = layers.Dense(256, activation="relu", name="char_proj")(char_cnn_features(c))
    if gated:
        g = layers.Dense(256, activation="sigmoid", name="fusion_gate")(layers.Concatenate()([wf, cf]))
        fused = layers.Add(name="gated_fusion")([layers.Multiply()([g, wf]),
                                                 layers.Multiply()([layers.Lambda(lambda t: 1.0 - t)(g), cf])])
    else:
        fused = layers.Concatenate(name="concat_fusion")([wf, cf])
    return classifier(fused, [w, c], "char_word_gated_fusion" if gated else "char_word_concat_fusion")

build_fusion(True).summary(line_length=120)


EXPERIMENTS = {   # name: (builder, which inputs it uses)
    "Baseline: mean-pooled embedding":            (build_baseline, ["words"]),
    "Word CNN, single kernel k=3 (512 filters)":  (lambda: build_word_cnn((3,), 512, "word_cnn_k3"), ["words"]),
    "Word CNN, multi-kernel k=2,3,4,5":           (build_word_cnn, ["words"]),
    "Char CNN only":                              (build_char_cnn, ["chars"]),
    "Extension: char-word concat fusion":         (lambda: build_fusion(False), ["words", "chars"]),
    "Extension: char-word GATED fusion (full)":   (lambda: build_fusion(True), ["words", "chars"]),
}

def pick(X, keys):
    return {k: X[k] for k in keys} if len(keys) > 1 else X[keys[0]]

results, histories, models = [], {}, {}
for name, (builder, keys) in EXPERIMENTS.items():
    keras.utils.set_random_seed(SEED)
    model = builder()
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(pick(X_tr, keys), y_tr, validation_data=(pick(X_val, keys), y_val), epochs=EPOCHS, batch_size=BATCH,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)], verbose=0)
    secs = time.time() - t0
    row = {"model": name, "params": model.count_params(), "epochs": len(h.history["loss"]), "train time (s)": round(secs, 1),
           "val acc": max(h.history["val_accuracy"])}
    for p in NOISE_LEVELS:
        row[f"test acc noise={p}"] = model.evaluate(pick(X_te_noisy[p], keys), y_te, verbose=0, batch_size=512)[1]
    results.append(row); histories[name] = h.history; models[name] = (model, keys)
    print(f"{name:45s} clean test {row['test acc noise=0.0']:.4f} | 20% noise {row.get('test acc noise=0.2', np.nan):.4f} | {secs:.0f}s")

res = pd.DataFrame(results)
res["drop at 20% noise"] = res["test acc noise=0.0"] - res["test acc noise=0.2"]
res = res.round(4)
res.to_csv(os.path.join(OUT, "p4_results.csv"), index=False)
print(res)


fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for name, h in histories.items():
    ax[0].plot(h["val_accuracy"], "-o", ms=3, label=name)
ax[0].set(title="Validation accuracy", xlabel="epoch"); ax[0].legend(fontsize=7)
for _, r in res.iterrows():
    ax[1].plot(NOISE_LEVELS, [r[f"test acc noise={p}"] for p in NOISE_LEVELS], "-o", label=r["model"])
ax[1].set(title="Robustness to spelling errors", xlabel="fraction of words misspelled", ylabel="test accuracy")
ax[2].barh(res["model"], res["test acc noise=0.0"], label="clean")
ax[2].barh(res["model"], res["test acc noise=0.2"], alpha=0.6, label="20% misspelled")
ax[2].set(xlim=(max(0, res["test acc noise=0.2"].min() - 0.05), 1), title="Test accuracy"); ax[2].legend()
savefig("p4_results.png")


full = res.set_index("model").loc["Extension: char-word GATED fusion (full)"]
ablation_rows = [
    ("Full model (word CNN + char CNN + gate)", "Extension: char-word GATED fusion (full)"),
    ("- gate (plain concatenation)",           "Extension: char-word concat fusion"),
    ("- char branch (word CNN only)",           "Word CNN, multi-kernel k=2,3,4,5"),
    ("- word branch (char CNN only)",           "Char CNN only"),
    ("- multiple kernels (single k=3)",         "Word CNN, single kernel k=3 (512 filters)"),
    ("- convolutions (mean-pooled baseline)",   "Baseline: mean-pooled embedding"),
]
abl = []
for label, model_name in ablation_rows:
    r = res.set_index("model").loc[model_name]
    abl.append({"configuration": label, "params": int(r["params"]),
                "clean acc": r["test acc noise=0.0"], "Δ clean vs full": r["test acc noise=0.0"] - full["test acc noise=0.0"],
                "20%-noise acc": r["test acc noise=0.2"], "Δ noisy vs full": r["test acc noise=0.2"] - full["test acc noise=0.2"]})
abl = pd.DataFrame(abl).round(4)
abl.to_csv(os.path.join(OUT, "p4_ablation.csv"), index=False)
print(abl)


# Confusion matrix and a few errors of the full model on the clean test set
from sklearn.metrics import confusion_matrix, classification_report
best_model, keys = models["Extension: char-word GATED fusion (full)"]
pred = best_model.predict(pick(X_te, keys), verbose=0, batch_size=512).argmax(1)
print(classification_report(y_te, pred, target_names=class_names, digits=4))
cm = confusion_matrix(y_te, pred)
plt.figure(figsize=(5, 4.5)); plt.imshow(cm, cmap="Blues")
plt.xticks(range(4), class_names, rotation=30); plt.yticks(range(4), class_names)
for i in range(4):
    for j in range(4):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.title("Gated fusion model - confusion matrix"); plt.xlabel("predicted"); plt.ylabel("true")
savefig("p4_confusion_matrix.png")

wrong = np.where(pred != y_te)[0][:5]
for i in wrong:
    print(f"[true {class_names[y_te[i]]} | pred {class_names[pred[i]]}] {x_te_txt[i][:150]}")


# Try your own headlines (with and without typos)
headlines = ["Apple unveils new chip to speed up artificial intelligence on laptops",
             "Aple unveils neww chpi to sped up artifical inteligence on laptpos",
             "India beat Australia by six wickets to win the series",
             "Oil prices climb as investors weigh supply cuts"]
for name in ["Word CNN, multi-kernel k=2,3,4,5", "Extension: char-word GATED fusion (full)"]:
    m, keys = models[name]
    p = m.predict(pick(encode(headlines), keys), verbose=0)
    print(name)
    for h, row in zip(headlines, p):
        print(f"   {class_names[row.argmax()]:9s} ({row.max():.2f})  {h}")
