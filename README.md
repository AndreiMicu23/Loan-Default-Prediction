## Loan Default Prediction

This project predicts whether a borrower will fully repay a loan or default (*Charged Off*), based on LendingClub loan data.  
It uses a **deep learning binary classification model** built with **TensorFlow** and **Keras**, and demonstrates the full end-to-end pipeline 
from raw data preprocessing to model evaluation.

---

## Project Overview

The goal is to identify financial risk by analyzing borrower attributes such as income, credit history, home ownership, and loan characteristics.  
The final model outputs a binary prediction: **Fully Paid (0)** or **Charged Off (1)**.

All processing and training were performed in a Jupyter Notebook.

---

## Steps & Methodology

### 1) Data Cleaning
- Imported the original LendingClub dataset (`lending_club_loan_two.csv`).
- Dropped irrelevant or redundant columns (e.g., identifiers, text fields, or columns with too many missing values).  
- **Filled missing values in `mort_acc`**:
  - Observed a strong correlation between `mort_acc` (number of mortgage accounts) and `total_acc` (total credit accounts).  
  - Grouped the dataset by `total_acc` and filled missing `mort_acc` values with the corresponding group mean.
- **Handled low-percentage missing data**:
  - Dropped rows with missing `revol_util` or `pub_rec_bankruptcies` (< 0.5% of total rows) using `dropna()`.
- Verified that no missing data remained before proceeding.

---

### 2) Feature Engineering
Feature transformation and encoding steps to prepare the data for model training:
- Converted categorical features (`home_ownership`, `verification_status`, `application_type`, etc.) to dummy variables with `pd.get_dummies()`.
- Replaced rare or inconsistent labels (e.g., `NONE`, `ANY`) with `"OTHER"`.
- Extracted **ZIP code** information from the `address` column.
- Converted the column `earliest_cr_line` from a date string to a numeric **year**.
- Dropped `issue_d` to avoid **data leakage** (since it represents when the loan was issued).
- Verified data consistency after transformation - total of **78 features** remained.

---

### 3) Train Test Split and Normalization
- Split the dataset into **80% training** and **20% testing** sets using `train_test_split()`.
- Applied **MinMaxScaler** to normalize all numeric features between 0 and 1.  
  - Fitted the scaler only on the training set (`X_train`) to prevent data leakage.  
  - Transformed both `X_train` and `X_test` accordingly.

---

### 4) Model Architecture
A simple but effective **Sequential Neural Network** built with Keras:

|  Layer  | Neurons | Activation | Dropout |
|---------|---------|------------|---------|
| Dense 1 |    78   |    ReLU    |   0.2   |
| Dense 2 |    39   |    ReLU    |   0.2   |  
| Dense 3 |    19   |    ReLU    |   0.2   |
| Output  |     1   |   Sigmoid  |    -    |

**Optimizer:** Adam  
**Loss function:** Binary Crossentropy  
**Epochs:** 25  
**Batch size:** 256  

This architecture was chosen to balance model complexity and overfitting risk.

---

### 5) Training Process
- The model was trained for **25 epochs**, showing stable convergence between training and validation loss.  
- Training loss decreased smoothly, while validation loss remained close, indicating no significant overfitting.

---

### 6) Evaluation & Predictions
- Evaluated the model using accuracy metrics and a **confusion matrix**.
- Model performed well on unseen test data, successfully distinguishing between *Fully Paid* and *Charged Off* loans.  
- Random sample predictions were tested and interpreted correctly.

---

## Results

- Clean and consistent loss curve between training and validation.  
- Good classification accuracy on unseen data.  
- Stable model with no evidence of overfitting.  
