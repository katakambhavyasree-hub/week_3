#EDP WEEK-3 
# Spam  Message Classifier

## Overview

In this project, I built a Spam Classifier using machine learning to classify SMS messages as Spam or Not Spam. 
The project focuses on text processing, TF-IDF vectorization, and Multinomial Naive Bayes.

---

## Objective

To build a machine learning model that can identify whether a given SMS message is spam or not spam.

---

## Dataset

The dataset contains SMS messages along with their corresponding classification labels.

| Column | Description |
|--------|-------------|
| sms | Text message used as the input feature |
| label | Target variable: `0` – Not Spam, `1` – Spam |

---

## Methodology

The project follows these steps:

1. Load the SMS dataset using Pandas.
2. Check and remove missing values.
3. Remove duplicate records.
4. Perform basic text preprocessing.
5. Separate the SMS messages and their labels.
6. Split the data into training and testing sets.
7. Convert text into numerical features using TF-IDF.
8. Train a **Multinomial Naive Bayes** classifier.
9. Predict the class of unseen SMS messages.
10. Evaluate the model using standard classification metrics.

---

## Machine Learning Techniques

### TF-IDF

**TF-IDF (Term Frequency–Inverse Document Frequency)** is used to convert SMS text into numerical feature vectors. 
It assigns importance to words based on their frequency within messages and across the dataset.

### Multinomial Naive Bayes

**Multinomial Naive Bayes** is used as the classification algorithm. 
It is well suited for text classification tasks such as spam detection.

---

## Evaluation Metrics

The model performance is measured using:

- **Accuracy** – Overall percentage of correctly classified messages.
- **Precision** – Measures how many messages predicted as spam are actually spam.
- **Recall** – Measures how many actual spam messages are correctly detected.
- **F1 Score** – Provides a balance between precision and recall.

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming |
| Pandas | Data Loading and Processing |
| Scikit-learn | Machine Learning |
| TF-IDF | Text Feature Extraction |
| Multinomial Naive Bayes | Text Classification |
| Git & GitHub | Version Control and Project Management |

---

## Project Structure

```text
Week-3-Spam-Classifier/
│
├── train.csv
├── week3.py
└── README.md
```

---

## Skills Developed

Python, Pandas, Text Processing, NLP Basics, TF-IDF, Feature and Label Selection, Train-Test Split, Naive Bayes Classification, Model Evaluation, Git & GitHub

---

## Learning Outcome

Through this project, I gained practical experience in handling text-based datasets and building a basic NLP classification model. 
I learned how to transform text into machine-readable features using TF-IDF and use those features to train and evaluate a Naive Bayes classifier for spam detection.

---

## Author

**Bhavya**

B.Tech –Information Technology 

GitHub: **Bhavyal-12**
