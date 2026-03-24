# Question-Answer Classification Project

A comprehensive machine learning and deep learning project for text classification of question-answer pairs with extensive exploratory data analysis, text preprocessing, and model comparison.

## 📋 Project Overview

This project performs an end-to-end analysis and implementation of multiple machine learning and neural network models for question-answer classification. It includes:

- **Exploratory Data Analysis (EDA):** Comprehensive data exploration with visualizations
- **Text Preprocessing:** Advanced text cleaning, tokenization, and normalization
- **Word Representations:** 
  - TF-IDF vectorization
  - Skip-gram word embeddings (Word2Vec)
- **Machine Learning Models:**
  - Logistic Regression with TF-IDF
- **Deep Learning Models:**
  - Dense Neural Networks (DNN)
  - SimpleRNN
  - GRU (Gated Recurrent Units)
  - LSTM (Long Short-Term Memory)
  - Bidirectional RNN/GRU/LSTM

**Total Experiments:** 9 different model configurations

## 📊 Dataset

The project uses a Question-Answer Classification dataset with the following files:

- `Question Answer Classification Dataset train.csv` - Training data
- `Question Answer Classification Dataset test.csv` - Test data

## 🛠️ Requirements

### Core Libraries
- **Data Processing:** pandas, numpy
- **Text Processing:** nltk, beautifulsoup4
- **Machine Learning:** scikit-learn
- **Deep Learning:** tensorflow, keras
- **Word Embeddings:** gensim
- **Visualization:** matplotlib, seaborn, wordcloud

### Installation

1. Clone or download the project
2. Install required packages:
```bash
pip install pandas numpy nltk beautifulsoup4 scikit-learn tensorflow gensim matplotlib seaborn wordcloud
```

3. NLTK data downloads (handled automatically in the notebook):
   - punkt
   - stopwords
   - wordnet
   - omw-1.4

## 🚀 Project Structure

The Jupyter notebook (`question_answer_classification.ipynb`) is organized as follows:

1. **Library Imports** - All required packages and dependencies
2. **GPU Configuration** - TensorFlow GPU setup for faster training
3. **Data Loading & Exploration** - Initial dataset inspection
4. **Text Preprocessing** - Cleaning, tokenization, and normalization
5. **EDA & Visualization** - Statistical analysis and visualizations
6. **Feature Engineering** - TF-IDF and Word2Vec embeddings
7. **Model Training & Evaluation:**
   - Logistic Regression with TF-IDF
   - Deep Learning models with various architectures
8. **Results & Comparison** - Performance metrics and visualizations

## 🔧 Key Features

### Text Preprocessing Pipeline
- HTML tag removal
- Lowercasing and special character handling
- Stopword removal
- Lemmatization and stemming
- Tokenization

### Model Evaluation Metrics
- Accuracy
- F1-Score (Macro and Weighted)
- Confusion Matrix
- Detailed Classification Report

### Visualizations
- Word clouds for text data
- Class distribution plots
- Confusion matrices
- Training history plots for neural networks
- Performance comparisons

## 💻 GPU Support

The notebook includes GPU configuration using TensorFlow. It automatically:
- Detects available GPU devices
- Enables memory growth to prevent memory overflow
- Configures GPU as the default device for faster model training

## 🎯 Usage

1. Open the notebook in Jupyter:
```bash
jupyter notebook question_answer_classification.ipynb
```

2. Run cells sequentially from top to bottom

3. Outputs will include:
   - EDA visualizations
   - Model performance metrics
   - Training progress and loss curves
   - Final model comparisons

## 📈 Expected Outputs

- Model accuracy scores
- Precision, Recall, F1-Score metrics
- Confusion matrices
- Word embeddings visualization
- Training and validation loss curves
- Comparative analysis of all 9 model configurations

## ⚙️ Configuration

Key parameters that can be adjusted:

- **Text preprocessing:** Stop words, lemmatization options
- **Word2Vec:** Vector dimension, window size, training parameters
- **Neural Networks:** Layer sizes, dropout rates, epochs, batch size
- **Hyperparameter tuning:** Via GridSearchCV for scikit-learn models

## 📝 Notes

- The notebook is designed to be run end-to-end
- GPU usage significantly speeds up neural network training
- Large datasets may require substantial memory
- Model training times vary depending on hardware and dataset size

## 🔍 Model Performance

Each model is evaluated using:
- **Training/Validation Split:** To prevent overfitting
- **Metrics:** Accuracy, Precision, Recall, F1-Score
- **Visualization:** Confusion matrices and performance curves

## 🤝 Contributing

Feel free to extend this project by:
- Adding more model architectures
- Experimenting with different hyperparameters
- Implementing ensemble methods
- Adding new preprocessing techniques

## 📄 License

This project is provided as-is for educational purposes.

## 📧 Contact

For questions or issues, please refer to the project repository.

---

**Last Updated:** March 2026
