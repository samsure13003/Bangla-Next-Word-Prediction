<div align="center">

<img src="photo/Bangla%20Next-Word%20Prediction%20Banner.png" alt="Bangla Next-Word Prediction project banner" width="100%">

# 🇧🇩 Bangla Next-Word Prediction

### A Word-Level Bidirectional LSTM Language Model for Bengali Text Prediction and Generation

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep_Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-GPL--3.0-blue?style=for-the-badge)](LICENSE)

**Predict the next Bengali word. Generate text. Explore language modeling.**

[![Open the live app](https://img.shields.io/badge/LIVE_DEMO-OPEN_APP-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://bangla-next-word-prediction-njeoyjmz6uhfq9rzb4jdqz.streamlit.app/)

[Explore Notebook](notebooks/Bangla_Next_Word_Bidirectional_RNN.ipynb) ·
[Dataset](https://huggingface.co/datasets/bigscience-data/roots_indic-bn_bangla_lm) ·
[Report an Issue](https://github.com/samsure13003/Bangla-Next-Word-Prediction/issues)

</div>

---

## 📌 Overview

Bangla Next-Word Prediction is a deep learning project that explores Bengali language modeling using a **Bidirectional Long Short-Term Memory (BiLSTM)** neural network.

The model takes a Bengali text sequence as input and predicts the most probable next word based on the available context.

An interactive Streamlit application allows users to experiment with the trained model, generate Bengali text, explore predictions, and inspect the tokenization process.

The model is trained using a document-level sample of the **BigScience ROOTS Indic Bengali Language Model Dataset**.

The primary objective is to build a reproducible Bengali language-modeling pipeline and demonstrate how recurrent neural networks can be applied to next-word prediction.

---

## 🎯 Project Objectives

- Develop a Bengali next-word prediction model using deep learning.
- Understand the application of Bidirectional LSTM in language modeling.
- Build a complete NLP pipeline, from text preprocessing to model evaluation.
- Evaluate language-model performance using perplexity and top-k accuracy.
- Serve the trained model through an interactive Streamlit application.
- Explore the limitations of word-level language modeling for Bengali text.

---

## ✨ Features

| Feature | Description |
|---|---|
| Next-Word Prediction | Predicts and ranks the most probable next Bengali words. |
| Text Generation | Generates Bengali text from a user-provided seed phrase. |
| Temperature Sampling | Controls randomness during text generation. |
| Top-K Sampling | Restricts word selection to the top K predictions. |
| Tokenizer Inspection | Displays token IDs and vocabulary information. |
| Input Visualization | Shows how input sequences are prepared for the model. |
| Model Evaluation | Displays saved evaluation metrics and training information. |
| Interactive Interface | Provides a user-friendly Streamlit application. |

---

## 🧠 Project Workflow

The project follows a complete NLP and deep learning workflow.

```text
             Bengali Text Dataset
                      |
                      ▼
              Data Preprocessing
                      |
                      ▼
             Document Deduplication
                      |
                      ▼
           Train / Validation / Test
                      |
                      ▼
             Word-Level Tokenization
                      |
                      ▼
           Next-Word Sequence Creation
                      |
                      ▼
                Word Embeddings
                      |
                      ▼
             Bidirectional LSTM
                      |
                      ▼
               Dense + Softmax
                      |
                      ▼
             Next-Word Prediction
                      |
                      ▼
             Streamlit Application
                      |
             ┌────────┴────────┐
             ▼                 ▼
       Word Prediction    Text Generation
```

---

## 🏗️ Model Architecture

The project uses a word-level Bidirectional LSTM neural network to predict the next Bengali word.

### Architecture Details

| Layer | Configuration | Purpose |
|---|---|---|
| Embedding | 128 dimensions | Converts word IDs into dense vector representations. |
| Spatial dropout | 0.15 | Regularizes the embedding sequence. |
| Bidirectional LSTM | 128 units per direction | Learns contextual representations from input sequences. |
| Dropout | 0.25 | Regularizes the recurrent representation. |
| Dense | 15,000 units with softmax activation | Produces a probability distribution over the vocabulary. |

**Total Parameters: 6,038,168**

### Why Bidirectional LSTM?

A traditional LSTM processes sequences in one direction.

A Bidirectional LSTM combines forward and backward recurrent representations, allowing the network to learn richer contextual representations during training.

This project explores how bidirectional sequence processing can be applied to Bengali next-word prediction.

**Note:** During inference, the model only receives the available preceding context. The backward LSTM processes that supplied context in reverse order; it does not access future words in the sentence being generated.

---

## 📚 Dataset

**Dataset:** [BigScience ROOTS Indic Bengali Language Model Dataset](https://huggingface.co/datasets/bigscience-data/roots_indic-bn_bangla_lm)

The dataset contains Bengali text collected for language-modeling research.

### Dataset Configuration

| Parameter | Value |
|---|---:|
| Source Dataset | ROOTS Indic Bengali |
| Source Split | Train |
| Maximum Unique Documents | 50,000 |
| Maximum Source Document Length | 20,000 characters |
| Training Documents | 45,000 |
| Validation Documents | 2,500 |
| Testing Documents | 2,500 |
| Maximum Vocabulary Size | 15,000 |
| Maximum Context Length | 15 tokens |
| Maximum Training Examples | 800,000 |
| Maximum Validation Examples | 100,000 |
| Maximum Testing Examples | 100,000 |

### Data Preprocessing

The following preprocessing operations were performed:

1. Removed duplicate and empty documents.
2. Applied Unicode NFC normalization.
3. Removed URLs and zero-width formatting characters.
4. Retained Bengali and commonly used text characters.
5. Split documents into individual sentences.
6. Fitted the tokenizer exclusively on training data.
7. Converted sentences into numerical token sequences.
8. Created next-word prediction examples.
9. Applied left padding to maintain consistent input dimensions.

**Data Leakage Prevention**

Documents were divided into training, validation, and testing partitions before creating sentence-level training examples.

This document-level splitting strategy helps prevent sentences from the same document appearing across different partitions.

---

## 🖼️ Application Screenshot

The screenshot below shows the Streamlit prediction interface with the model
loaded and ready for Bengali text input.

<div align="center">

<img src="photo/Screenshot%202026-12-21%20220446.png" alt="Streamlit app showing the Bangla next-word prediction interface" width="90%">

</div>

---

## 📊 Model Evaluation

The trained model was evaluated using the following metrics:

- Cross-Entropy Loss
- Perplexity (PPL)
- Top-1 Accuracy
- Top-5 Accuracy

### Evaluation Results

| Metric | Validation | Test |
|---|---:|---:|
| Loss | 5.9365 | 5.9084 |
| Perplexity | 378.59 | 368.13 |
| Top-1 Accuracy | 19.30% | 19.98% |
| Top-5 Accuracy | 33.04% | 33.60% |

### Additional Evaluation Information

| Metric | Result |
|---|---:|
| Test OOV Target Rate | 14.52% |
| Unigram Baseline Test Perplexity | 1,664.41 |
| Training Epochs | 13 |

### Understanding the Results

**Top-1 Accuracy**

The correct next word is the model's highest-probability prediction approximately 19.98% of the time on the test set.

**Top-5 Accuracy**

The correct next word appears among the five highest-probability predictions approximately 33.60% of the time.

**Perplexity**

Measures how uncertain a language model is when predicting the next word. Lower values generally indicate better predictive performance.

The model achieves lower test perplexity than the reported unigram baseline.

However, the OOV rate indicates that a considerable proportion of target words are outside the tokenizer's vocabulary.

These results represent the specific dataset sample and training configuration used in this experiment.

### Training Visualization

<div align="center">

<img src="artifacts_bn_lm/training_curves.png" alt="Training and validation metrics" width="85%">

</div>

---

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Deep Learning | TensorFlow 2.18 |
| Neural Network API | Keras |
| Numerical Computing | NumPy |
| Data Visualization | Matplotlib |
| Dataset Access | Hugging Face Datasets |
| Interactive Application | Streamlit |
| Development Environment | Jupyter Notebook |
| Version Control | Git & GitHub |

---

## 📁 Project Structure

```text
Bangla-Next-Word-Prediction/
│
├── photo/
│   ├── Bangla Next-Word Prediction Banner.png
│   └── Screenshot 2026-12-21 220446.png
│
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
│
├── notebooks/
│   └── Bangla_Next_Word_Bidirectional_RNN.ipynb
│
├── data_bn_lm/
│   └── roots_indic_bn_lm_docs_50000.txt
│
└── artifacts_bn_lm/
    ├── bangla_next_word_bilstm.keras
    ├── bangla_bilstm_best.keras
    ├── bangla_tokenizer.pkl
    ├── training_report.json
    ├── training_curves.png
    └── training_log.csv
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Streamlit application and prediction functions. |
| `requirements.txt` | Application dependencies. |
| `notebooks/` | Complete model development and training workflow. |
| `data_bn_lm/` | Cached Bengali text documents. |
| `bangla_next_word_bilstm.keras` | Saved trained model. |
| `bangla_tokenizer.pkl` | Fitted word-level tokenizer. |
| `training_report.json` | Saved training configuration and evaluation information. |
| `training_curves.png` | Training and validation visualization. |
| `photo/Bangla Next-Word Prediction Banner.png` | Project banner used at the top of this README. |
| `photo/Screenshot 2026-12-21 220446.png` | Screenshot of the Streamlit prediction interface. |

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Basic knowledge of Python and NLP

### 1. Clone the Repository

```bash
git clone https://github.com/samsure13003/Bangla-Next-Word-Prediction.git
cd Bangla-Next-Word-Prediction
```

### 2. Create a Virtual Environment

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**macOS / Linux**

```bash
python3.11 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip
```

### 3. Install Dependencies

**Windows (PowerShell)**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**
```bash
python -m pip install -r requirements.txt
```

The Windows command uses the virtual environment's interpreter directly so
dependencies are installed into the same environment used to launch Streamlit.

TensorFlow is a relatively large dependency, so installation may take several minutes.

---

## 💻 Running the Application

Start the Streamlit application from the project directory.

**Windows**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux**

```bash
python -m streamlit run app.py
```

Once the application starts, open the local URL displayed in your terminal.

### Required Model Artifacts

Make sure the following files are available inside `artifacts_bn_lm/`:

```text
artifacts_bn_lm/
├── bangla_next_word_bilstm.keras
└── bangla_tokenizer.pkl
```

The `training_report.json` file is optional.

The model and tokenizer must come from the same training run to ensure consistent inference.

---

## 🔬 Reproducing the Training Process

To reproduce the complete model development process:

1. Open the Jupyter Notebook:

   `notebooks/Bangla_Next_Word_Bidirectional_RNN.ipynb`

2. Install the additional notebook dependencies required for dataset access, training, and visualization.

3. Execute the notebook cells sequentially.

4. Download and preprocess the Bengali dataset.

5. Generate training, validation, and testing sequences.

6. Train the Bidirectional LSTM model.

7. Evaluate the model using the selected evaluation metrics.

8. Save the trained model, tokenizer, and evaluation artifacts.

**Note:** The application's `requirements.txt` contains runtime dependencies. Reproducing the complete training workflow may require additional packages.

---

## ⚠️ Limitations

Although the model demonstrates Bengali next-word prediction, it has several limitations:

**1. Vocabulary Limitation**

The word-level tokenizer cannot represent every Bengali word. Unseen words are mapped to an OOV token.

**2. Limited Context**

The model uses a maximum context length of 15 tokens, which restricts its ability to capture longer-range dependencies.

**3. Prediction Quality**

Generated text may contain grammatical errors, repetitive phrases, or semantically inconsistent sentences.

**4. Dataset Coverage**

Training and evaluation use a capped sample from the original dataset's training split.

**5. Generalization**

Performance may vary across different Bengali writing styles, domains, and text sources.

**6. Model Architecture**

LSTM-based architectures have limitations when modeling complex long-range language dependencies compared with modern Transformer-based language models.

---

## 🔮 Future Improvements

Potential directions for further development include:

- Experiment with Bengali subword tokenization techniques such as BPE and SentencePiece.
- Explore Transformer-based language-model architectures.
- Fine-tune pretrained multilingual language models for Bengali text prediction.
- Increase vocabulary coverage and reduce OOV occurrences.
- Experiment with attention mechanisms.
- Improve text-generation quality through better sampling strategies.
- Evaluate performance on independently sourced Bengali datasets.
- Compare LSTM, GRU, and Transformer-based architectures.

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

If you find a bug or have an idea for improving the project:

1. Fork this repository.
2. Create a new feature branch.
3. Make your changes.
4. Submit a pull request.

For major changes, please open an issue first to discuss your proposed improvements.

---

## 📜 License

This project is distributed under the **GNU General Public License v3.0**.

See the [LICENSE](LICENSE) file for additional information.

---

## 🙏 Acknowledgements

Special thanks to:

- [BigScience](https://huggingface.co/bigscience) for the ROOTS dataset initiative.
- [Hugging Face](https://huggingface.co/) for providing access to the dataset.
- [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/) for deep learning tools.
- [Streamlit](https://streamlit.io/) for making interactive ML applications easier to build.

---

<div align="center">

### 🇧🇩 Built with ❤️ for Bengali Language Technology

**Exploring Deep Learning and Natural Language Processing for Bangla.**

If you find this project useful, consider giving it a ⭐!

</div>
