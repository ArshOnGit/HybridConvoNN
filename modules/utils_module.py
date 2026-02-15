import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score
import torch
from tqdm import tqdm
import random
from scipy.signal import welch
from scipy.stats import sem

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Data preparation
# -----------------------------
def prepare_cnn_data(lkdataset):
    signal_data = []
    labels = []

    for lkdata in lkdataset:
        signal = lkdata.data                  # (signal x chan)
        signal = np.transpose(signal)         # (chan x signal)
        signal_tensor = torch.from_numpy(signal).float()
        signal_data.append(signal_tensor)

        if lkdata.label == 0:
            newlabel = torch.tensor(0.0)
        else:
            newlabel = torch.tensor(1.0)

        labels.append(newlabel)

    return signal_data, labels


# -----------------------------
# Evaluation (HYBRID-AWARE)
# -----------------------------
def evaluate_binary_accuracy(model, eval_loader):
    model.eval()

    all_preds = []
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for batch in eval_loader:
            # unpack hybrid input
            if len(batch) == 3:
                x_time, x_freq, labels = batch
                logits = model(x_time, x_freq)
            else:
                x, labels = batch
                logits = model(x)

            probs = torch.sigmoid(logits).view(-1)
            preds = (probs > 0.5).long()

            all_scores.extend(probs.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.view(-1).cpu().tolist())

    accuracy = accuracy_score(all_labels, all_preds)
    return accuracy * 100, all_preds, all_labels, all_scores



# -----------------------------
# Performance metrics
# -----------------------------
def perf_metrics(y_true, y_pred, y_score):
    y_true = list(map(int, y_true))
    y_pred = list(map(int, y_pred))
    y_score = list(map(float, y_score))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    accuracy = accuracy_score(y_true, y_pred)

    # Safeguard denominators
    tp = cm[1, 1]
    tn = cm[0, 0]
    fp = cm[0, 1]
    fn = cm[1, 0]

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) > 0 else 0.0
    )

    # AUC requires both classes to be present
    if len(set(y_true)) == 2:
        auc = roc_auc_score(y_true, y_score)
    else:
        auc = 0.5  # neutral value, explicitly defined

    print("Confusion Matrix:\n", cm)
    print(f"Accuracy: {accuracy * 100:.2f}")
    print(f"Precision: {precision * 100:.2f}")
    print(f"Sensitivity (Recall): {sensitivity * 100:.2f}")
    print(f"Specificity: {specificity * 100:.2f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUC Score: {auc:.4f}")

    return cm, sensitivity, precision, f1, auc



# -----------------------------
# Model trainer (FIXED)
# -----------------------------
def model_trainer(model, train_loader, val_loader, training_arg):

    modelfullpath = training_arg['modelfullpath']
    criterion = training_arg['criterion']
    optimizer = training_arg['optimizer']
    num_epochs = training_arg['epochs']
    patience = training_arg['patience']
    random_seed = training_arg['seed']

    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    np.random.seed(random_seed)

    num_batches = len(train_loader)
    best_val_accuracy = -1
    counter = 0

    average_epoch_loss_all = []
    acc_train_all = []
    acc_val_all = []

    tr_est_temp, tr_labels_temp, tr_scores_temp = [], [], []
    v_est_temp, v_labels_temp, v_scores_temp = [], [], []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for batch_time, batch_freq, batch_labels in tqdm(
                train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'
            ):

            batch_time = batch_time.to(device)
            batch_freq = batch_freq.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()

            output = model(batch_time, batch_freq).squeeze()
            loss = criterion(output, batch_labels)
            
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # ---- end of batch loop ----

        average_epoch_loss = total_loss / num_batches
        average_epoch_loss_all.append(average_epoch_loss)

        accuracy, tr_est, tr_labels, tr_scores = evaluate_binary_accuracy(
            model, train_loader
        )
        v_accuracy, val_est, val_labels, val_scores = evaluate_binary_accuracy(
            model, val_loader
        )

        acc_train_all.append(accuracy)
        acc_val_all.append(v_accuracy)

        tr_est_temp.append(tr_est)
        tr_labels_temp.append(tr_labels)
        tr_scores_temp.append(tr_scores)

        v_est_temp.append(val_est)
        v_labels_temp.append(val_labels)
        v_scores_temp.append(val_scores)

        if v_accuracy > best_val_accuracy:
            best_val_accuracy = v_accuracy
            torch.save(model.state_dict(), modelfullpath)
            counter = 0
            print(f'Model saved | Val Acc: {best_val_accuracy:.2f}')
        else:
            counter += 1

        if counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break

    results = {
        'epoch_loss': average_epoch_loss_all,
        'training_acc': acc_train_all,
        'validation_acc': acc_val_all,
        'train_results': {
            'labels': tr_labels_temp,
            'scores': tr_scores_temp,
            'pred': tr_est_temp
        },
        'validation_results': {
            'labels': v_labels_temp,
            'scores': v_scores_temp,
            'pred': v_est_temp
        }
    }

    return results


# -----------------------------
# PSD utilities
# -----------------------------
def get_PSD(epochs, fs, nperseg=1024):
    psd_list = []
    freqs = None

    for epoch in epochs:
        freqs, psd = welch(epoch, fs=fs, nperseg=nperseg)
        psd_list.append(psd)

    psd_array = np.array(psd_list)
    avg_psd = np.mean(psd_array, axis=0)
    sem_psd = sem(psd_array, axis=0)

    return avg_psd, sem_psd, freqs


def get_group_signals(sigdata, labels, group=0, channel=None):
    epochs = []
    for i, label in enumerate(labels):
        if label[0] == group:
            if channel is None:
                epoch = torch.mean(sigdata[i], axis=0)
            else:
                epoch = sigdata[i][channel, :]
            epochs.append(epoch)
    return epochs
