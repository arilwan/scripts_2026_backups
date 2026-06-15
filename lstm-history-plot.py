import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec

# os.chdir('lstm')

# # Now you can access it like before: loaded_history['auc']

def plot_roc_from_history(history_data, filename='training_performance.png'):
    # =========================
    # Configuration
    # =========================
    TITLE_SIZE = 16
    SUBTITLE_SIZE = 14
    AXIS_LABEL_SIZE = 16
    TICK_LABEL_SIZE = 13
    LEGEND_SIZE = 12
    LINE_WIDTH = 2.5
    LINE_COLOUR = 'black'

    # =========================
    # Best epoch (Validation AUC)
    # =========================
    best_epoch = np.argmax(history_data['val_auc'])
    best_auc = history_data['val_auc'][best_epoch]
    # best_auc = history_data['accuracy'][best_epoch]

    # =========================
    # Figure & layout
    # =========================
    fig = plt.figure(figsize=(18, 6), dpi=300)
    gs = gridspec.GridSpec(1, 2, wspace=0.28)

    # =========================
    # AUC Plot
    # =========================
    ax1 = fig.add_subplot(gs[0, 0])

    ax1.plot(history_data['auc'],
             label='Train ROC-AUC',
             linewidth=LINE_WIDTH)

    ax1.plot(history_data['val_auc'],
             label='Validation ROC-AUC',
             linewidth=LINE_WIDTH)

    ax1.axvline(best_epoch,
                linestyle='--',
                linewidth=2,
                alpha=0.7,
            #    color=LINE_COLOUR,      # <-- this sets the color
                label='Best Epoch')

    ax1.scatter(best_epoch, best_auc, s=90, zorder=5)

    ax1.set_title(
        f'Model ROC-AUC\nBest: {best_auc:.4f} at Epoch {best_epoch}',
        fontsize=SUBTITLE_SIZE,
        weight='bold'
    )

    ax1.set_xlabel('Number of Epochs', fontsize=AXIS_LABEL_SIZE, labelpad=10)
    ax1.set_ylabel('ROC-AUC', fontsize=AXIS_LABEL_SIZE, labelpad=10)

    ax1.set_ylim(0.65, 1.01)
    ax1.tick_params(axis='both', labelsize=TICK_LABEL_SIZE)
    ax1.grid(True, linestyle='--', alpha=0.4)

    ax1.legend(fontsize=LEGEND_SIZE, frameon=True)

    # =========================
    # Loss Plot
    # =========================
    ax2 = fig.add_subplot(gs[0, 1], sharex=ax1)

    ax2.plot(history_data['loss'],
             label='Train Loss',
             linewidth=LINE_WIDTH)

    ax2.plot(history_data['val_loss'],
             label='Validation Loss',
             linewidth=LINE_WIDTH)

    ax2.axvline(best_epoch,
                linestyle='--',
                linewidth=2,
            #    color=LINE_COLOUR,
                alpha=0.7)

    ax2.set_title('Model Loss', fontsize=SUBTITLE_SIZE, weight='bold')

    ax2.set_xlabel('Number of Epochs', fontsize=AXIS_LABEL_SIZE, labelpad=10)
    ax2.set_ylabel('Loss', fontsize=AXIS_LABEL_SIZE, labelpad=10)
    # added line below
    ax1.set_ylim(0.4, 1.01)

    ax2.tick_params(axis='both', labelsize=TICK_LABEL_SIZE)
    ax2.grid(True, linestyle='--', alpha=0.4)

    ax2.legend(fontsize=LEGEND_SIZE, frameon=True)

    # =========================
    # Final layout & save
    # =========================
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, bbox_inches='tight')

    print(f"History plot saved as {filename}.png")

def plot_accuracy_from_history(history_data, filename='training_performance.png'):

    # =========================
    # Configuration
    # =========================
    TITLE_SIZE = 16
    SUBTITLE_SIZE = 14
    AXIS_LABEL_SIZE = 16
    TICK_LABEL_SIZE = 13
    LEGEND_SIZE = 12
    LINE_WIDTH = 2.5

    # =========================
    # Best epoch (Validation Accuracy)
    # =========================
    best_epoch = np.argmax(history_data['val_accuracy'])
    best_acc = history_data['val_accuracy'][best_epoch]

    # =========================
    # Figure & layout
    # =========================
    fig = plt.figure(figsize=(18, 6), dpi=300)
    gs = gridspec.GridSpec(1, 2, wspace=0.28)

    # =========================
    # Accuracy Plot
    # =========================
    ax1 = fig.add_subplot(gs[0, 0])

    ax1.plot(history_data['accuracy'],
             label='Train Accuracy',
             linewidth=LINE_WIDTH)

    ax1.plot(history_data['val_accuracy'],
             label='Validation Accuracy',
             linewidth=LINE_WIDTH)

    ax1.axvline(best_epoch,
                linestyle='--',
                linewidth=2,
                alpha=0.7,
                label='Best Epoch')

    ax1.scatter(best_epoch, best_acc, s=90, zorder=5)

    ax1.set_title(
        f'Model Accuracy\nBest: {best_acc:.4f} at Epoch {best_epoch}',
        fontsize=SUBTITLE_SIZE,
        weight='bold'
    )

    ax1.set_xlabel('Number of Epochs', fontsize=AXIS_LABEL_SIZE, labelpad=10)
    ax1.set_ylabel('Accuracy', fontsize=AXIS_LABEL_SIZE, labelpad=10)

    ax1.set_ylim(0.0, 1.01)
    ax1.tick_params(axis='both', labelsize=TICK_LABEL_SIZE)
    ax1.grid(True, linestyle='--', alpha=0.4)

    ax1.legend(fontsize=LEGEND_SIZE, frameon=True)

    # =========================
    # Loss Plot
    # =========================
    ax2 = fig.add_subplot(gs[0, 1], sharex=ax1)

    ax2.plot(history_data['loss'],
             label='Train Loss',
             linewidth=LINE_WIDTH)

    ax2.plot(history_data['val_loss'],
             label='Validation Loss',
             linewidth=LINE_WIDTH)

    ax2.axvline(best_epoch,
                linestyle='--',
                linewidth=2,
                alpha=0.7)

    ax2.set_title('Model Loss', fontsize=SUBTITLE_SIZE, weight='bold')

    ax2.set_xlabel('Number of Epochs', fontsize=AXIS_LABEL_SIZE, labelpad=10)
    ax2.set_ylabel('Loss', fontsize=AXIS_LABEL_SIZE, labelpad=10)

    ax2.tick_params(axis='both', labelsize=TICK_LABEL_SIZE)
    ax2.grid(True, linestyle='--', alpha=0.4)

    ax2.legend(fontsize=LEGEND_SIZE, frameon=True)

    # =========================
    # Final layout & save
    # =========================
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

    print(f"History plot saved as {filename}")

destination_dir = 'lstm/geolife' # lstm/many-to-one
os.chdir(destination_dir)
with open('training_history.json', 'r') as f:
    loaded_history = json.load(f)
    
plot_roc_from_history(loaded_history, 'roc-auc') # -bs-32
# plot_accuracy_from_history(loaded_history, 'model-accuracy')
