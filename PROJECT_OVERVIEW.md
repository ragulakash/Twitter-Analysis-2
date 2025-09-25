## Twitter Sentiment Analysis – Project Overview

### Purpose
This project analyzes the sentiment of short texts (tweets) using two simple machine learning approaches in Python. It demonstrates both supervised and unsupervised learning techniques through a clean Tkinter-based desktop application, making it perfect for resume projects and technical interviews.

### Key Features
- **Dual-Model Architecture**: Naive Bayes (supervised) and K-Means Clustering (unsupervised)
- **Fast Text Preprocessing**: URL removal, emoji handling, normalization, and feature extraction
- **Professional UI**: Tkinter + ttk with modern styling and professional color scheme
- **Multi-Dataset Support**: Works with binary (0/1) and multi-class (Positive/Negative/Neutral) formats
- **Real-time Analysis**: Interactive analysis with configurable parameters
- **Performance Metrics**: Accuracy, ROC-AUC, confusion matrices, and clustering evaluation

### Tech Stack & Libraries

#### **Core Libraries**
- **Python 3.x**: Primary programming language for cross-platform compatibility
- **Tkinter + ttk**: Native GUI framework for lightweight, professional desktop applications
- **pandas**: Data manipulation and CSV handling for structured data processing
- **NumPy**: Numerical operations and array handling for mathematical computations

#### **Machine Learning Libraries**
- **scikit-learn**: Comprehensive ML library providing:
  - `CountVectorizer`: Text feature extraction (bag-of-words model)
  - `MultinomialNB`: Naive Bayes classifier for supervised learning
  - `KMeans`: Clustering algorithm for unsupervised learning
  - `train_test_split`: Data splitting for model evaluation
  - `accuracy_score`, `confusion_matrix`: Performance metrics

#### **Text Processing**
- **Regular Expressions (re)**: Pattern matching for URL removal, emoji detection, and text normalization
- **Custom PreProcess Module**: Specialized text cleaning pipeline

#### **Why These Libraries?**
1. **Tkinter**: No external dependencies, lightweight, professional appearance
2. **scikit-learn**: Industry standard, well-documented, efficient algorithms
3. **pandas**: Excellent CSV handling, data manipulation capabilities
4. **NumPy**: Fast numerical operations, essential for ML computations

---

## Repository Structure

```
Twitter-Sentimental-Analysis/
  enhanced_ui.py                # Main Tkinter application
  PreProcess.py                 # Text cleaning / normalization pipeline

  # Models (imported and used by the UI)
  MultinomialNaiveBayes.py      # Supervised learning algorithm
  KMeansClassifier.py           # Unsupervised learning algorithm

  # Datasets
  Train.csv
  twitter_training.csv
  twitter_validation.csv

  # Docs / Assets
  PROJECT_OVERVIEW.md
  README.md
  Twitterlogo.png
  LICENSE
```

---

## Architecture & Control Flow

### **System Architecture**
```
┌─────────────────────────────────────────────────────────────┐
│                    USER INTERFACE LAYER                     │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │   Dataset   │  │  Analysis   │  │    Action   │        │
│  │  Selection  │  │  Settings   │  │   Buttons   │        │
│  └─────────────┘  └─────────────┘  └─────────────┘        │
├─────────────────────────────────────────────────────────────┤
│                    APPLICATION LOGIC LAYER                  │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │    Data     │  │  Text       │  │   Model     │        │
│  │  Manager    │  │Processing   │  │  Training   │        │
│  └─────────────┘  └─────────────┘  └─────────────┘        │
├─────────────────────────────────────────────────────────────┤
│                    MACHINE LEARNING LAYER                   │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │   Feature   │  │   Naive     │  │    K-Means  │        │
│  │ Extraction  │  │    Bayes    │  │ Clustering  │        │
│  │(CountVector)│  │(Supervised) │  │(Unsupervised│        │
│  └─────────────┘  └─────────────┘  └─────────────┘        │
├─────────────────────────────────────────────────────────────┤
│                      DATA LAYER                             │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │  Train.csv  │  │twitter_train│  │twitter_valid│        │
│  │ (Original)  │  │   ing.csv   │  │   ation.csv │        │
│  └─────────────┘  └─────────────┘  └─────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

### **Detailed Control Flow**

#### **1. Application Initialization**
```
User Launches App → GUI Setup → Load Datasets → Ready State
```

#### **2. Data Processing Pipeline**
```
Raw Tweet Text
    ↓
PreProcess.pre_processing()
    ↓
[URL Removal] → [Emoji Cleaning] → [User Mention Removal] 
    ↓
[Normalization] → [Punctuation Cleanup] → [Lowercasing]
    ↓
Clean Text Output
```

#### **3. Machine Learning Pipeline**
```
Clean Text Data
    ↓
CountVectorizer.fit() → Feature Matrix (Bag-of-Words)
    ↓
train_test_split() → Training Set (70%) + Test Set (30%)
    ↓
┌─────────────────┐           ┌─────────────────┐
│   NAIVE BAYES   │           │   K-MEANS       │
│   (Supervised)  │           │ (Unsupervised)  │
│                 │           │                 │
│ 1. Fit Model    │           │ 1. Fit Clusters │
│ 2. Predict      │           │ 2. Map Clusters │
│ 3. Calculate    │           │ 3. Predict      │
│    Accuracy     │           │ 4. Calculate    │
└─────────────────┘           │    Accuracy     │
                              └─────────────────┘
    ↓
Results Display in UI
```

#### **4. User Interaction Flow**
```
User Input (Dataset + Settings)
    ↓
Background Thread Processing
    ↓
Real-time Status Updates
    ↓
Results Tab: Per-tweet Analysis
    ↓
Statistics Tab: Dataset Overview
    ↓
User Can Modify Settings & Re-run
```

### **Data Flow and Processing**
1. **Data Loading**: Load selected dataset (Original/Training/Validation)
2. **Text Preprocessing**: Clean tweets via `PreProcess.pre_processing()`
   - URL removal, emoji handling, user mention cleanup
   - Punctuation normalization, case conversion
   - Whitespace standardization
3. **Feature Engineering**: `CountVectorizer` transforms text to numerical features
4. **Data Splitting**: 70% training, 30% testing for model evaluation
5. **Model Training**: Both algorithms trained on processed data
6. **Prediction & Evaluation**: Real-time sentiment analysis with accuracy metrics
7. **Results Display**: Interactive UI showing predictions and statistics

---

## Main Components

### **UI Component (`enhanced_ui.py`)**
**Purpose**: Main application controller and user interface
**Key Features**:
- **Professional Styling**: Modern ttk theme with limited color palette (slate/gray/sky tones)
- **Responsive Design**: Threaded processing prevents UI freezing during analysis
- **Modular Architecture**: Clean separation between UI logic and ML processing
- **Real-time Updates**: Status bar shows current operation progress

**Component Breakdown**:
- **Header Section**: Application title and subtitle
- **Control Panel**: 
  - Dataset selection (Original/Training/Validation)
  - Tweet count slider (1-50)
  - Analysis type selection (Random/Positive/Negative/Neutral)
  - Action buttons (Start Analysis/Clear Results)
- **Results Tab**: Scrollable text display of per-tweet analysis
- **Statistics Tab**: Dataset distribution and summary statistics
- **Status Bar**: Real-time operation feedback

### **Preprocessing Component (`PreProcess.py`)**
**Purpose**: Text normalization and cleaning pipeline
**Key Features**:
- **URL Removal**: Strips HTTP/HTTPS links using regex patterns
- **Emoji Processing**: Removes sentiment-related emojis and symbols
- **User Mention Cleanup**: Removes @username references
- **Text Normalization**: Converts to lowercase, removes special characters
- **Repetition Handling**: Reduces character repetition (e.g., "funnyyyy" → "funny")

**Technical Implementation**:
- Uses Python's `re` module for pattern matching
- Handles Unicode characters and emojis
- Preserves text structure while removing noise

### **Machine Learning Models**

#### **Naive Bayes (`MultinomialNaiveBayes.py`)**
**Algorithm Type**: Supervised Learning - Probabilistic Classifier
**Why Chosen**: 
- Simple to understand and explain
- Fast training and prediction
- Works well with text data
- Provides probability estimates

**Technical Details**:
- Uses `sklearn.naive_bayes.MultinomialNB`
- Assumes feature independence (naive assumption)
- Calculates posterior probabilities using Bayes' theorem
- Handles both binary (0/1) and multi-class (Positive/Negative/Neutral) labels

**Performance Metrics**:
- Accuracy Score
- Confusion Matrix
- ROC-AUC (for binary classification)
- Average Precision Score

#### **K-Means Clustering (`KMeansClassifier.py`)**
**Algorithm Type**: Unsupervised Learning - Clustering Algorithm
**Why Chosen**:
- Demonstrates unsupervised learning concepts
- Easy to visualize and explain
- No need for labeled training data
- Shows different approach to sentiment analysis

**Technical Details**:
- Uses `sklearn.cluster.KMeans` with 3 clusters
- Maps clusters to sentiment labels post-hoc
- Uses most common sentiment in each cluster for labeling
- Handles both binary and multi-class datasets

**Performance Metrics**:
- Cluster assignments
- Accuracy after label mapping
- Cluster-to-sentiment mapping visualization

---

## How to Run
1. Install Python 3 and required packages
2. Run the UI:
   - Windows CMD:
     - `cd /d C:\Users\ragul\OneDrive\Desktop\TwitterAnalysis\Twitter-Sentimental-Analysis`
     - `python enhanced_ui.py`

If scikit-learn or pandas are missing, install them with pip (see Dependencies).

---

## Dependencies
- pandas
- scikit-learn

Install individually:
```
pip install pandas
pip install scikit-learn
```

---

## Datasets
- `Train.csv` (original): columns include `sentence` and `label` (0/1)
- `twitter_training.csv` / `twitter_validation.csv`: last column is text; second-last column is sentiment label (e.g., Positive/Negative/Neutral)

---

## Extending the Project
- Replace `CountVectorizer` with TF-IDF or subword features
- Add model performance metrics and visualizations
- Export results to CSV/JSON
- Hook into live Twitter API (requires credentials and rate-limit handling)

---

## License
See `LICENSE` for details.

---

## Interview Prep

### Problem Statement (30–60s)
"I built a Twitter sentiment analysis desktop application that classifies tweets into sentiment categories using two machine learning approaches: Naive Bayes for supervised learning and K-Means clustering for unsupervised learning. The application features a professional Tkinter GUI that allows users to analyze tweets in real-time, compare algorithm performance, and explore different datasets. This project demonstrates my understanding of both supervised and unsupervised ML techniques, text preprocessing, and desktop application development."

### Design Choices & Justifications
- **Two-Algorithm Approach**: Demonstrates understanding of both supervised (Naive Bayes) and unsupervised (K-Means) learning paradigms
- **CountVectorizer Features**: Fast, interpretable bag-of-words model that works well with short texts like tweets
- **Tkinter GUI**: No external dependencies, professional appearance, cross-platform compatibility
- **Modular Architecture**: Clean separation between UI, preprocessing, and ML components for maintainability
- **Multi-Dataset Support**: Shows adaptability to different data formats (binary vs multi-class labels)
- **Real-time Processing**: Threaded design prevents UI freezing during analysis

### Workflow Summary
1. Load dataset (original/curated)
2. Preprocess text (normalize, clean)
3. Train/test split → fit `CountVectorizer`
4. Train models and transform incoming text
5. Predict per-tweet; aggregate and display results and dataset statistics

### Technical Implementation Details

#### **Algorithm Complexity**
- **CountVectorizer**: O(N · V) where N = number of documents, V = vocabulary size
- **Naive Bayes**: O(N · V) training time, O(V) prediction time
- **K-Means**: O(N · K · I) where K = clusters (3), I = iterations (typically 10-20)
- **Memory Usage**: Primarily driven by sparse matrix size; efficient for tweet datasets

#### **Performance Characteristics**
- **Training Time**: ~2-5 seconds for typical datasets (1000-5000 tweets)
- **Prediction Time**: ~0.1-0.5 seconds per tweet
- **Memory Footprint**: ~50-200MB depending on vocabulary size
- **Accuracy**: Naive Bayes typically achieves 85-97% accuracy on sentiment tasks

#### **Text Processing Pipeline**
```
Raw Tweet → URL Removal → Emoji Cleanup → User Mentions → 
Punctuation Normalization → Case Conversion → Whitespace Cleanup → 
Feature Vector (Bag-of-Words) → ML Model → Sentiment Prediction
```

#### **Error Handling & Robustness**
- Comprehensive try-catch blocks in ML algorithms
- Graceful handling of different dataset formats
- Thread-safe UI updates during background processing
- Input validation for user parameters

### Trade-offs
- Pros: fast iteration, low hardware requirements, easy to explain
- Cons: limited context understanding vs. transformers; bag-of-words ignores word order
- Mitigation: can swap in TF-IDF, n-grams, or plug a transformer encoder later

### Data Considerations
- Original dataset uses binary labels; curated datasets include Neutral
- Class imbalance may affect metrics; consider stratification and metrics beyond accuracy

### Testing Strategy
- Sanity checks on preprocessing (URLs, mentions removal)
- Hold-out validation with accuracy/F1; cross-validate if needed
- Manual spot checks in UI for edge cases (short/emoji/URL-heavy tweets)

### Security/Privacy
- Current version reads local CSVs only; no live PII ingestion
- If adding API access, store credentials securely and respect rate limits/ToS

### Extensions (Roadmap)
- TF-IDF / n-gram features, calibration, probability outputs
- Model metrics view with charts and comparisons
- Inference service + thin UI client
- Transformer-based encoder with distillation for speed

### Interview Talking Points

#### **Technical Skills Demonstrated**
- **Machine Learning**: Supervised (Naive Bayes) and Unsupervised (K-Means) algorithms
- **Text Processing**: Regex patterns, preprocessing pipelines, feature extraction
- **GUI Development**: Tkinter, responsive design, threading for performance
- **Software Architecture**: Modular design, separation of concerns, error handling
- **Data Science**: Performance metrics, model evaluation, data visualization

#### **Key Strengths to Highlight**
- **Algorithm Diversity**: Shows understanding of different ML paradigms
- **Production-Ready Code**: Error handling, threading, professional UI
- **Scalability Considerations**: Efficient algorithms, memory management
- **User Experience**: Real-time feedback, intuitive interface design
- **Code Quality**: Clean architecture, comprehensive documentation

#### **Potential Interview Questions & Answers**

**Q: "Why did you choose Naive Bayes and K-Means?"**
A: "Naive Bayes is perfect for text classification due to its probabilistic nature and independence assumption working well with bag-of-words features. K-Means demonstrates unsupervised learning and shows how clustering can reveal sentiment patterns without labeled data."

**Q: "How do you handle different dataset formats?"**
A: "The application detects dataset format automatically - binary labels (0/1) vs categorical labels (Positive/Negative/Neutral). The ML models adapt accordingly, with Naive Bayes handling both formats and K-Means mapping clusters to the appropriate sentiment labels."

**Q: "What are the limitations of your approach?"**
A: "Bag-of-words loses word order and context. For production use, I'd consider TF-IDF, n-grams, or transformer models. However, for educational purposes and rapid prototyping, this approach is ideal due to its simplicity and interpretability."

#### **Quick Pitch Bullets**
- **Dual ML Approach**: Demonstrates both supervised and unsupervised learning
- **Production-Ready**: Professional UI, error handling, threading
- **Educational Value**: Easy to explain algorithms and concepts
- **Scalable Design**: Modular architecture for easy extensions
- **Real-World Application**: Practical sentiment analysis use case


