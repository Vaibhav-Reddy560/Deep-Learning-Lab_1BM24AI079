"""Program 5 — A Basic RNN and Backpropagation Through Time in NumPy, Gradient Checking, Hidden-state Visualization and Spoken-digit Classification

Script version of the notebook in this folder. Run: python Program5_NumPy_RNN_BPTT_SpokenDigits.py
Figures and tables are written to ./outputs/ (set QUICK_RUN = True for a fast test run)."""


import matplotlib
matplotlib.use("Agg")          # save figures to files instead of opening windows


# Install first:  pip install -q librosa
import os, subprocess
if not os.path.exists('free-spoken-digit-dataset'):
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/Jakobovski/free-spoken-digit-dataset.git'], check=True)


import os, time, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa

SEED = 42
np.random.seed(SEED)
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
plt.rcParams["figure.dpi"] = 110

def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.show()


QUICK_RUN = False
HIDDEN = 64
EPOCHS = 5 if QUICK_RUN else 60
BATCH = 32
LR = 3e-3
CLIP = 5.0
T_MAX = 40          # MFCC frames per utterance (pad / truncate)
N_MFCC = 13


class VanillaRNN:
    """Many-to-one Elman RNN, fully vectorised over a mini-batch. X has shape (B, T, D)."""

    def __init__(self, input_dim, hidden_dim, output_dim, seed=SEED, dtype=np.float64):
        r = np.random.default_rng(seed)
        q, _ = np.linalg.qr(r.normal(size=(hidden_dim, hidden_dim)))
        self.p = {
            "Wxh": r.normal(0, 1 / np.sqrt(input_dim), (input_dim, hidden_dim)).astype(dtype),
            "Whh": q.astype(dtype),                                    # orthogonal recurrent init
            "bh":  np.zeros(hidden_dim, dtype),
            "Why": r.normal(0, 1 / np.sqrt(hidden_dim), (hidden_dim, output_dim)).astype(dtype),
            "by":  np.zeros(output_dim, dtype),
        }
        self.H = hidden_dim

    def forward(self, X):
        B, T, _ = X.shape
        H = np.zeros((B, T + 1, self.H), dtype=X.dtype)                # H[:, 0] = h_0 = 0
        for t in range(T):
            H[:, t + 1] = np.tanh(X[:, t] @ self.p["Wxh"] + H[:, t] @ self.p["Whh"] + self.p["bh"])
        logits = H[:, T] @ self.p["Why"] + self.p["by"]
        return logits, (X, H)

    @staticmethod
    def softmax_ce(logits, y):
        z = logits - logits.max(axis=1, keepdims=True)
        prob = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        B = len(y)
        loss = -np.log(prob[np.arange(B), y] + 1e-12).mean()
        dlogits = prob.copy(); dlogits[np.arange(B), y] -= 1; dlogits /= B
        return loss, dlogits, prob

    def backward(self, dlogits, cache):
        """Backpropagation through time. Returns gradients and the norm of dL/dh_t for every t."""
        X, H = cache
        B, T, _ = X.shape
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        g["Why"] = H[:, T].T @ dlogits
        g["by"] = dlogits.sum(axis=0)
        dh = dlogits @ self.p["Why"].T                                 # dL/dh_T
        dh_norms = np.zeros(T)
        for t in reversed(range(T)):
            dh_norms[t] = np.linalg.norm(dh) / B
            dz = dh * (1.0 - H[:, t + 1] ** 2)                         # through tanh
            g["Wxh"] += X[:, t].T @ dz
            g["Whh"] += H[:, t].T @ dz
            g["bh"] += dz.sum(axis=0)
            dh = dz @ self.p["Whh"].T                                  # pass to h_{t-1}
        return g, dh_norms

    def loss(self, X, y):
        return self.softmax_ce(self.forward(X)[0], y)[0]


rng = np.random.default_rng(0)
gc_rnn = VanillaRNN(input_dim=4, hidden_dim=6, output_dim=3, seed=1)
Xg, yg = rng.normal(size=(5, 7, 4)), rng.integers(0, 3, 5)

logits, cache = gc_rnn.forward(Xg)
_, dlog, _ = gc_rnn.softmax_ce(logits, yg)
analytic, _ = gc_rnn.backward(dlog, cache)

eps, rows = 1e-5, []
for name, P in gc_rnn.p.items():
    numeric = np.zeros_like(P)
    it = np.nditer(P, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = P[i]
        P[i] = old + eps; lp = gc_rnn.loss(Xg, yg)
        P[i] = old - eps; lm = gc_rnn.loss(Xg, yg)
        P[i] = old
        numeric[i] = (lp - lm) / (2 * eps)
    rel = np.abs(analytic[name] - numeric) / np.maximum(np.abs(analytic[name]) + np.abs(numeric), 1e-12)
    rows.append({"parameter": name, "shape": P.shape, "max abs diff": np.abs(analytic[name] - numeric).max(),
                 "max relative error": rel.max(), "passed (<1e-6)": bool(rel.max() < 1e-6)})
grad_check = pd.DataFrame(rows)
grad_check.to_csv(os.path.join(OUT, "p5_gradient_check.csv"), index=False)
print(grad_check)


files = sorted(glob.glob("free-spoken-digit-dataset/recordings/*.wav"))
print("recordings found:", len(files))

def mfcc_sequence(path):
    audio, sr = librosa.load(path, sr=8000)
    audio, _ = librosa.effects.trim(audio, top_db=30)
    m = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, n_fft=256, hop_length=128)
    return m.T                                                        # (frames, 13)

t0 = time.time()
seqs, labels, speakers, reps = [], [], [], []
for f in files:
    digit, speaker, rep = os.path.basename(f)[:-4].split("_")
    seqs.append(mfcc_sequence(f)); labels.append(int(digit)); speakers.append(speaker); reps.append(int(rep))
labels, reps = np.array(labels), np.array(reps)
frame_counts = np.array([len(s) for s in seqs])
print(f"MFCC extraction: {time.time() - t0:.1f}s | frames per utterance: min {frame_counts.min()}, "
      f"median {np.median(frame_counts):.0f}, max {frame_counts.max()} -> using T_MAX = {T_MAX}")

test_mask = reps < 5
train_frames = np.concatenate([s for s, te in zip(seqs, test_mask) if not te])
mu, sd = train_frames.mean(axis=0), train_frames.std(axis=0) + 1e-8      # statistics from training data only

def to_fixed(s):
    s = (s - mu) / sd
    s = s[:T_MAX]                                                     # truncate long utterances
    return np.vstack([np.zeros((T_MAX - len(s), N_MFCC)), s])          # pre-pad short ones

X_all = np.stack([to_fixed(s) for s in seqs]).astype(np.float64)
X_test, y_test = X_all[test_mask], labels[test_mask]
X_trval, y_trval = X_all[~test_mask], labels[~test_mask]
perm = np.random.default_rng(SEED).permutation(len(X_trval))
n_val = len(X_trval) // 10
X_val, y_val = X_trval[perm[:n_val]], y_trval[perm[:n_val]]
X_train, y_train = X_trval[perm[n_val:]], y_trval[perm[n_val:]]
np.savez_compressed(os.path.join(OUT, "fsdd_mfcc_prepared.npz"), X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test, mu=mu, sd=sd)
print("train", X_train.shape, "| val", X_val.shape, "| test", X_test.shape)

fig, ax = plt.subplots(1, 4, figsize=(15, 3))
for a, d in zip(ax, [0, 3, 7, 9]):
    i = np.where(y_train == d)[0][0]
    a.imshow(X_train[i].T, aspect="auto", origin="lower", cmap="magma"); a.set(title=f"digit {d}", xlabel="frame", ylabel="MFCC")
savefig("p5_mfcc_examples.png")


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def clip_by_global_norm(grads, max_norm):
    total = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if total > max_norm:
        grads = {k: g * (max_norm / total) for k, g in grads.items()}
    return grads, total

def evaluate(model, X, y, bs=256):
    losses, correct = [], 0
    for i in range(0, len(X), bs):
        logits, _ = model.forward(X[i:i + bs])
        l, _, prob = model.softmax_ce(logits, y[i:i + bs])
        losses.append(l * len(prob)); correct += (prob.argmax(1) == y[i:i + bs]).sum()
    return sum(losses) / len(X), correct / len(X)

rnn = VanillaRNN(N_MFCC, HIDDEN, 10)
untrained_rnn = VanillaRNN(N_MFCC, HIDDEN, 10)                       # kept for the before/after comparison
opt = Adam(rnn.p, lr=LR)
hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "grad_norm": []}
best_val, best_params = -1, None
r = np.random.default_rng(SEED)
t0 = time.time()
for epoch in range(EPOCHS):
    order = r.permutation(len(X_train)); norms = []
    for i in range(0, len(X_train), BATCH):
        idx = order[i:i + BATCH]
        logits, cache = rnn.forward(X_train[idx])
        _, dlogits, _ = rnn.softmax_ce(logits, y_train[idx])
        grads, _ = rnn.backward(dlogits, cache)
        grads, gn = clip_by_global_norm(grads, CLIP)
        norms.append(gn)
        opt.step(rnn.p, grads)
    tl, ta = evaluate(rnn, X_train, y_train); vl, va = evaluate(rnn, X_val, y_val)
    for k, v in zip(hist, [tl, ta, vl, va, np.mean(norms)]):
        hist[k].append(v)
    if va > best_val:
        best_val, best_params = va, {k: v.copy() for k, v in rnn.p.items()}
    if epoch % 5 == 0 or epoch == EPOCHS - 1:
        print(f"epoch {epoch + 1:3d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f} | mean grad norm {np.mean(norms):.2f}")
print(f"training time: {time.time() - t0:.0f}s")
rnn.p = best_params
test_loss, test_acc = evaluate(rnn, X_test, y_test)
print(f"\nTEST accuracy (best-validation weights): {test_acc:.4f} | test loss {test_loss:.4f}")


fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation"); ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend()
ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="validation"); ax[1].set(title="Accuracy", xlabel="epoch"); ax[1].legend()
ax[2].plot(hist["grad_norm"]); ax[2].axhline(CLIP, color="r", ls="--", label=f"clip = {CLIP}"); ax[2].set(title="Mean gradient norm (before clipping)", xlabel="epoch"); ax[2].legend()
savefig("p5_training_curves.png")

from sklearn.metrics import confusion_matrix, classification_report
pred = np.concatenate([rnn.forward(X_test[i:i + 256])[0].argmax(1) for i in range(0, len(X_test), 256)])
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(5.5, 4.8)); plt.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xticks(range(10)); plt.yticks(range(10)); plt.xlabel("predicted digit"); plt.ylabel("true digit")
plt.title(f"NumPy RNN - spoken digits (test acc {test_acc:.3f})")
savefig("p5_confusion_matrix.png")
print(classification_report(y_test, pred, digits=3))


# (a) Heat-map of all 64 hidden units over time for one utterance of three digits, before and after training
fig, ax = plt.subplots(2, 3, figsize=(16, 6))
for col, d in enumerate([0, 4, 8]):
    i = np.where(y_test == d)[0][0]
    for row, (model, title) in enumerate([(untrained_rnn, "untrained"), (rnn, "trained")]):
        _, (_, H) = model.forward(X_test[i:i + 1])
        im = ax[row, col].imshow(H[0, 1:].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax[row, col].set(title=f"digit {d} - {title}", xlabel="time step t", ylabel="hidden unit")
fig.colorbar(im, ax=ax, shrink=0.6, label="h_t value")
plt.savefig(os.path.join(OUT, "p5_hidden_heatmaps.png"), bbox_inches="tight"); plt.show()


# (b) PCA trajectories: how the hidden state moves through state space as an utterance is read
_, (_, H_all) = rnn.forward(X_test)
H_flat = H_all[:, 1:].reshape(-1, HIDDEN)
mean = H_flat.mean(axis=0)
_, _, Vt = np.linalg.svd(H_flat - mean, full_matrices=False)
proj = (H_all[:, 1:] - mean) @ Vt[:2].T                                  # (N, T, 2)

colors = plt.cm.tab10(np.arange(10))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for d in range(10):
    for i in np.where(y_test == d)[0][:3]:
        ax[0].plot(proj[i, :, 0], proj[i, :, 1], color=colors[d], alpha=0.6, lw=1)
        ax[0].scatter(proj[i, -1, 0], proj[i, -1, 1], color=colors[d], s=40, edgecolor="k", zorder=3)
    ax[1].scatter(proj[y_test == d, -1, 0], proj[y_test == d, -1, 1], color=colors[d], s=12, label=str(d))
ax[0].set(title="Hidden-state trajectories (3 per digit; dot = final state)", xlabel="PC 1", ylabel="PC 2")
ax[1].set(title="Final hidden state h_T of every test utterance", xlabel="PC 1", ylabel="PC 2"); ax[1].legend(title="digit", ncol=2)
savefig("p5_hidden_trajectories.png")


# (c) How the BPTT gradient dL/dh_t shrinks as it travels back in time (vanishing gradients)
plt.figure(figsize=(7, 3.8))
for model, label in [(untrained_rnn, "untrained"), (rnn, "trained")]:
    logits, cache = model.forward(X_train[:256])
    _, dlog, _ = model.softmax_ce(logits, y_train[:256])
    _, dh_norms = model.backward(dlog, cache)
    plt.semilogy(range(1, T_MAX + 1), dh_norms, "-o", ms=3, label=label)
plt.xlabel("time step t (T = last frame)"); plt.ylabel("||dL/dh_t|| (log scale)"); plt.legend()
plt.title("Gradient magnitude flowing back through time")
savefig("p5_bptt_gradient_norms.png")

summary = pd.DataFrame([{"hidden units": HIDDEN, "parameters": sum(v.size for v in rnn.p.values()), "epochs": EPOCHS,
                         "best val acc": best_val, "test acc": test_acc,
                         "gradient check passed": bool(grad_check["passed (<1e-6)"].all())}])
summary.to_csv(os.path.join(OUT, "p5_summary.csv"), index=False)
print(summary)
