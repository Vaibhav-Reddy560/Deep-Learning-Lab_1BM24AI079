# Deep Learning Lab — Self Learning Programs (Continuous Evaluation)

**Name:** _your name_  **USN:** _your USN_

| # | Program | Code |
|---|---|---|
| 1 | Batch / stochastic / mini-batch GD; momentum & adaptive optimizers with constant vs scheduled LR; overfitting, dropout, L2, augmentation, early stopping; plain vs residual MLP (Fashion-MNIST) | [Program_1_GD_Optimizers_Regularization](Program_1_GD_Optimizers_Regularization) |
| 2 | Hugging Face Hub, dataset loading and model cards; convolution & max-pooling in NumPy; kernel size / stride / padding; basic CNN for CIFAR-10 | [Program_2_HuggingFace_NumPyConv_CNN](Program_2_HuggingFace_NumPyConv_CNN) |
| 3 | Plain vs residual CNNs, batch normalization, data augmentation; MobileNetV2 frozen feature extraction vs partial fine-tuning; feature maps and Grad-CAM | [Program_3_ResNet_TransferLearning_GradCAM](Program_3_ResNet_TransferLearning_GradCAM) |
| 4 | Multi-kernel 1D CNN for AG News vs mean-pooled embedding baseline; extension: gated character–word fusion, robustness to spelling errors; ablation | [Program_4_TextCNN_AGNews](Program_4_TextCNN_AGNews) |
| 5 | Basic RNN and BPTT in NumPy; numerical gradient check; hidden-state visualization; spoken-digit classification from MFCC sequences | [Program_5_NumPy_RNN_BPTT_SpokenDigits](Program_5_NumPy_RNN_BPTT_SpokenDigits) |
| 6 | SimpleRNN vs LSTM vs GRU on a memory task; vanishing/exploding gradients and clipping; stacked & bidirectional sentiment classifier with masking | [Program_6_RNN_LSTM_GRU_Sentiment](Program_6_RNN_LSTM_GRU_Sentiment) |

Each folder has the same program as a Jupyter notebook (`.ipynb`) and a script (`.py`), plus `screenshots/` for the output screenshots.

## Running
* **Google Colab (recommended):** upload the notebook → *Runtime → Change runtime type → GPU* → *Run all*.
* **Locally:** `pip install -r requirements.txt`, then `python ProgramN_....py` (figures and tables go to `outputs/`).
* Set `QUICK_RUN = True` at the top of any program for a fast test run.

Datasets download automatically: Fashion-MNIST, CIFAR-10 and IMDB through `keras.datasets`; CIFAR-10 (Program 2) and AG News through the Hugging Face Hub; spoken digits from the Free Spoken Digit Dataset on GitHub.
