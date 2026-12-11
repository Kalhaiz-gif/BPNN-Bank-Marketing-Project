# ISP560 Group Project - BPNN from scratch (NumPy) on the UCI Bank Marketing dataset
# Goal: predict whether a client subscribes to a term deposit (y = yes/no)
# pandas = read and prepare data, matplotlib = graphs, NumPy = the neural network

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # save graphs as image files
import matplotlib.pyplot as plt

SEED = 42
DATA_FILE = "bank_marketing.xlsx"
SHEET = "Bank_marketing_sheet"
BATCH_SIZE = 128
CSV_DIR, PLOT_DIR = "Result_tables", "Plot_images"
os.makedirs(CSV_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=150)
    plt.close()


# ============ 1. LOAD AND UNDERSTAND THE DATA ============
if DATA_FILE.endswith(".xlsx"):
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET)
else:
    df = pd.read_csv(DATA_FILE, sep=";")

print("Shape:", df.shape)
df.info()
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\n'unknown' values:\n", (df == "unknown").sum())
print("\nClass balance:\n", df["y"].value_counts(normalize=True).round(3))
attributes_before = df.shape[1] - 1

# ============ 2. PRE-PROCESSING ============
# 2.1 'duration' is only known AFTER the call, so using it is data leakage
df = df.drop(columns=["duration"])

# 'day' (day of month) and 'balance' are kept: both are known BEFORE the call

target = "y"
binary_cols = ["default", "housing", "loan"]
category_cols = ["job", "marital", "education", "contact", "month", "poutcome"]
numeric_cols = [c for c in df.columns if c not in binary_cols + category_cols + [target]]
print("\nNumerical columns  :", numeric_cols)
print("Binary columns     :", binary_cols)
print("Categorical columns:", category_cols)
print("Target             :", target)

# 2.2 Outlier check (IQR rule)
outliers = []
for c in numeric_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    outliers.append({"column": c, "min": df[c].min(), "max": df[c].max(),
                     "outliers": int(((df[c] < low) | (df[c] > high)).sum())})
outliers = pd.DataFrame(outliers)
print("\nOutlier check:\n", outliers.to_string(index=False))
outliers.to_csv(os.path.join(CSV_DIR, "outliers.csv"), index=False)

df[numeric_cols].hist(bins=30, figsize=(10, 7))
save_plot("distribution_before.png")

# 2.3 Yes/No to 1/0 (features and target)
for c in binary_cols + [target]:
    df[c] = df[c].map({"no": 0, "yes": 1})

# 2.4 pdays = -1 means never contacted before: add a flag, then use 0
df["previously_contacted"] = (df["pdays"] != -1).astype(int)
df["pdays"] = df["pdays"].replace(-1, 0)

# 2.5 Log transform to reduce the effect of outliers
for c in ["campaign", "previous", "pdays"]:
    df[c] = np.log1p(df[c])
# balance can be negative, so keep its sign
df["balance"] = np.sign(df["balance"]) * np.log1p(np.abs(df["balance"]))

# 2.6 One-hot encoding for categorical columns
df = pd.get_dummies(df, columns=category_cols, dtype=int)

X_df = df.drop(columns=target)
y = df[target].to_numpy().reshape(-1, 1)
X = X_df.to_numpy(dtype=float)
print(f"\nInput attributes before: {attributes_before} | features after: {X.shape[1]}")


# ============ 3. DATA PARTITIONING (stratified, NumPy) ============
def stratified_split(y, test_size, seed):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for label in [0, 1]:                          # split each class separately
        idx = rng.permutation(np.where(y.ravel() == label)[0])
        n_test = int(round(len(idx) * test_size))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return rng.permutation(train_idx), rng.permutation(test_idx)


train_idx, test_idx = stratified_split(y, 0.20, SEED)       # 80% train, 20% test
X_train, y_train, X_test, y_test = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
print("X_train:", X_train.shape, "| X_test:", X_test.shape)

# Fill missing numbers using TRAINING medians only (does nothing if there are none)
medians = np.nan_to_num(np.nanmedian(X_train, axis=0))
X_train = np.where(np.isnan(X_train), medians, X_train)
X_test = np.where(np.isnan(X_test), medians, X_test)

# Min-Max scaling: numerical columns only, learned from the training set
num_pos = [X_df.columns.get_loc(c) for c in numeric_cols]
col_min = X_train[:, num_pos].min(axis=0)
col_range = X_train[:, num_pos].max(axis=0) - col_min
col_range[col_range == 0] = 1
print("\nBefore scaling:\n", pd.DataFrame(X_train[:5, num_pos], columns=numeric_cols).round(3))
X_train[:, num_pos] = (X_train[:, num_pos] - col_min) / col_range
X_test[:, num_pos] = (X_test[:, num_pos] - col_min) / col_range
print("\nAfter scaling:\n", pd.DataFrame(X_train[:5, num_pos], columns=numeric_cols).round(3))

# Validation set (15% of training) is used to choose the model. The test set is not.
fit_idx, val_idx = stratified_split(y_train, 0.15, SEED)
X_fit, y_fit, X_val, y_val = X_train[fit_idx], y_train[fit_idx], X_train[val_idx], y_train[val_idx]

# Oversample the 'yes' class in the learning set only
rng = np.random.default_rng(SEED)
yes_idx = np.where(y_fit.ravel() == 1)[0]
no_idx = np.where(y_fit.ravel() == 0)[0]
extra = rng.choice(yes_idx, size=len(no_idx) - len(yes_idx), replace=True)
bal_idx = rng.permutation(np.concatenate([no_idx, yes_idx, extra]))
X_bal, y_bal = X_fit[bal_idx], y_fit[bal_idx]


# ============ 4. BPNN FROM SCRATCH ============
# Architecture: input layer -> 1 hidden layer (sigmoid) -> 1 output node (sigmoid)
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def init_weights(n_input, n_hidden, seed=SEED):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(1 / n_input), (n_input, n_hidden)),
            "b1": np.zeros((1, n_hidden)),
            "W2": rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, 1)),
            "b2": np.zeros((1, 1))}


def forward(X, p):
    A1 = sigmoid(X @ p["W1"] + p["b1"])      # hidden layer output
    A2 = sigmoid(A1 @ p["W2"] + p["b2"])     # output = probability of 'yes'
    return A1, A2


def log_loss(y, prob):                       # binary cross-entropy
    prob = np.clip(prob, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob)))


def balanced_loss(X, y, p):                  # both classes count equally
    prob = forward(X, p)[1]
    return (log_loss(y[y == 0], prob[y == 0]) + log_loss(y[y == 1], prob[y == 1])) / 2


def backward(X, y, A1, A2, p):
    d2 = (A2 - y) / len(y)                   # error at the output node
    d1 = (d2 @ p["W2"].T) * A1 * (1 - A1)    # error sent back to the hidden layer
    return {"W2": A1.T @ d2, "b2": d2.sum(axis=0, keepdims=True),
            "W1": X.T @ d1, "b1": d1.sum(axis=0, keepdims=True)}


def update(p, grads, lr):                    # gradient descent
    for key in p:
        p[key] -= lr * grads[key]


def train(n_hidden, lr, epochs):
    p = init_weights(X_bal.shape[1], n_hidden)
    rng = np.random.default_rng(SEED)
    train_hist, val_hist = [], []
    for epoch in range(epochs):
        order = rng.permutation(len(X_bal))
        for start in range(0, len(order), BATCH_SIZE):       # mini-batches
            batch = order[start:start + BATCH_SIZE]
            A1, A2 = forward(X_bal[batch], p)                # 1. forward
            grads = backward(X_bal[batch], y_bal[batch], A1, A2, p)   # 2. gradients
            update(p, grads, lr)                             # 3. update weights
        train_hist.append(balanced_loss(X_fit, y_fit, p))    # same measure for both,
        val_hist.append(balanced_loss(X_val, y_val, p))      # so they can be compared
    return p, train_hist, val_hist


def evaluate(X, y, p):
    prob = forward(X, p)[1]
    pred = (prob >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"Accuracy": (tp + tn) / len(y), "Precision": precision, "Recall": recall,
            "F1": f1, "Loss": log_loss(y, prob)}, np.array([[tn, fp], [fn, tp]])


# ============ 5. DEMONSTRATE THE LEARNING PROCESS ============
demo = init_weights(X_bal.shape[1], 5)
Xd, yd = X_bal[:32], y_bal[:32]
A1, A2 = forward(Xd, demo)
grads = backward(Xd, yd, A1, A2, demo)

# Gradient check: our formula against a numerical estimate (should be almost equal)
eps, original = 1e-5, demo["W2"][0, 0]
demo["W2"][0, 0] = original + eps
loss_plus = log_loss(yd, forward(Xd, demo)[1])
demo["W2"][0, 0] = original - eps
loss_minus = log_loss(yd, forward(Xd, demo)[1])
demo["W2"][0, 0] = original

print("\n--- One learning step ---")
print("Loss before update :", round(log_loss(yd, A2), 5))
print("Weight before      :", round(float(original), 6))
print("Gradient (backprop):", round(float(grads["W2"][0, 0]), 6))
print("Gradient (check)   :", round((loss_plus - loss_minus) / (2 * eps), 6))
update(demo, grads, 0.1)
print("Weight after       :", round(float(demo["W2"][0, 0]), 6))
print("Loss after update  :", round(log_loss(yd, forward(Xd, demo)[1]), 5))

# ============ 6. EXPERIMENTS (25 runs) ============
results, best = [], None


def experiment(group, n_hidden, lr, epochs):
    global best
    p, train_hist, val_hist = train(n_hidden, lr, epochs)
    score, _ = evaluate(X_val, y_val, p)
    row = {"No": len(results) + 1, "Group": group, "Hidden": n_hidden, "LR": lr,
           "Epochs": epochs, "Train_loss": train_hist[-1], "Val_loss": val_hist[-1],
           **{"Val_" + k: v for k, v in score.items() if k != "Loss"}}
    results.append(row)
    print(f"Run {row['No']:2d}: hidden={n_hidden:2d} lr={lr:<4} epochs={epochs:3d} "
          f"val_loss={val_hist[-1]:.4f} val_F1={score['F1']:.4f}")
    if best is None or score["F1"] > best["f1"]:
        best = {"f1": score["F1"], "p": p, "train": train_hist, "val": val_hist, **row}
    return score["F1"]


# Part A: learning rate x hidden neurons (20 runs, 100 epochs each)
for lr in [0.01, 0.05, 0.1, 0.5]:
    for n_hidden in [5, 10, 20, 40, 60]:
        experiment("lr_hidden", n_hidden, lr, 100)

# Part B: number of epochs, using the best lr and hidden size from Part A
base_hidden, base_lr = best["Hidden"], best["LR"]
for epochs in [10, 25, 50, 200, 400]:
    experiment("epochs", base_hidden, base_lr, epochs)

table = pd.DataFrame(results).round(4)
table.to_csv(os.path.join(CSV_DIR, "experiments.csv"), index=False)

part_a = table[table["Group"] == "lr_hidden"]
for column, other, name, title in [("LR", "Hidden", "effect_learning_rate.png", "Learning rate"),
                                   ("Hidden", "LR", "effect_hidden_neurons.png", "Hidden neurons")]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["Val_loss", "Val_F1"]):
        for value, group in part_a.groupby(other):
            ax.plot(group[column].astype(str), group[metric], marker="o", label=f"{other}={value}")
        ax.set_xlabel(title)
        ax.set_ylabel(metric)
        ax.legend()
    save_plot(name)

epoch_runs = table[(table["Hidden"] == base_hidden) & (table["LR"] == base_lr)].sort_values("Epochs")
plt.plot(epoch_runs["Epochs"], epoch_runs["Train_loss"], marker="o", label="Training loss")
plt.plot(epoch_runs["Epochs"], epoch_runs["Val_loss"], marker="o", label="Validation loss")
plt.xlabel("Number of epochs")
plt.ylabel("Balanced loss")
plt.legend()
save_plot("effect_epochs.png")

# ============ 7. FINAL MODEL AND EVALUATION ============
print(f"\nBest run: {best['No']} | input={X.shape[1]}, hidden={best['Hidden']}, output=1 | "
      f"lr={best['LR']}, epochs={best['Epochs']}, batch={BATCH_SIZE}, activation=sigmoid")

train_score, _ = evaluate(X_train, y_train, best["p"])
test_score, cm = evaluate(X_test, y_test, best["p"])
final = pd.DataFrame([{"Set": "Training", **train_score}, {"Set": "Testing", **test_score}]).round(4)
print(final.to_string(index=False))
print("Confusion matrix (rows = actual, columns = predicted):\n", cm)
final.to_csv(os.path.join(CSV_DIR, "final_results.csv"), index=False)

plt.plot(best["train"], label="Training loss")
plt.plot(best["val"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Balanced loss")
plt.title("Learning curve of best model")
plt.legend()
save_plot("loss_curve.png")

plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xticks([0, 1], ["no", "yes"])
plt.yticks([0, 1], ["no", "yes"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion matrix (test set)")
save_plot("confusion_matrix.png")

# ============ 8. SAVE THE MODEL ============
np.savez("bpnn_bank_model.npz", **best["p"], medians=medians, col_min=col_min,
         col_range=col_range, columns=np.array(X_df.columns, dtype=str))
print("\nDone. See the Result_tables and Plot_images folders.")
