# Merchant fraud risk scoring

<p align="center">
  <a href="https://www.cashfree.com/hp">
    <img src="./assets/cashfree-logo-dark.svg" alt="Cashfree" width="220">
  </a>
</p>

This project was completed for the **Cashfree risk-scoring take-home assignment**. It follows the assignment's merchant-onboarding risk-scoring workflow using a public merchant-fraud dataset as a stand-in.

## Dataset

I used the public [Fraud Detection in E-Commerce Company](https://github.com/SumanthLazarus/Fraud-Detection-in-Ecommerce-Company-Complete-Project) merchant-fraud dataset. The dataset has 54,213 merchants, 54,213 labels, and 54,213 order rows. The target is `Fraudster`: 1 means the merchant is a fraudster and 0 means it is not.

This is a much closer stand-in for merchant onboarding than the credit-card transaction dataset because each row is a merchant and the target is merchant fraudulency. It is still not a real payment-gateway onboarding dataset. The source project describes a fictional e-commerce company and does not provide a documented real-world provenance for the labels.

The bad outcome is rare: 5,025 fraudsters out of 54,213, or 9.27%.

## Outcome

I predicted `Fraudster = 1`.

I gained a merchant-level target, which is closer to the assignment's merchant risk problem. I gave up a real merchant application decision, real chargeback/collapse outcome, application decision timestamp, real business registration/owner/bank data, and documented label-generation quality.

The dataset only has one outcome. A real onboarding project would want a future outcome such as “merchant fraud, chargeback, or collapse within 90 days,” plus application-time business and owner information.

## Data and decision-time leakage

The merchant table has:

- `Merchant_ID`
- `Ecommerce_Provider_ID`
- `Merchant_Registration_Date`
- `Registered_Device_ID`
- `Gender`
- `Age`
- `IP_Address`

The order table has one order row per merchant:

- `Customer_ID`
- `Order_ID`
- `Date_of_Order`
- `Order_Value_USD`
- `Order_Source`
- `Order_Payment_Method`
- `Merchant_ID`

The target table has `Merchant_ID` and `Fraudster`.

There are no missing cells in the downloaded tables. There are no duplicate rows. `Merchant_ID` is unique in merchant and label tables. The order table has one order per merchant.

The order data is post-onboarding behavior in the real-world interpretation. A payment gateway would not know a merchant's order history at the moment of application. I excluded order data from the primary application-time model.

The primary model used only:

- age
- gender
- registration year/month/day/hour
- IP first octet

`Registered_Device_ID` and full `IP_Address` were not used because they are nearly unique. `Ecommerce_Provider_ID` was constant. The full IP address could be used for shared-IP counts, but the dataset has no documented IP country/ownership meaning.

I also built a behavior model using order value, order source, payment method, and order date. This model is shown only as a leakage comparison. It would not be valid for an application-time decision because order behavior would not be known then.

## Model

The primary model is logistic regression with:

- standard scaling for numeric features
- one-hot encoding for categorical features
- balanced class weights
- 80/20 stratified train/test split
- seed 42

The behavior model uses the same setup plus order features.

The exact model performance is in `results/metrics.json`.

On the test set, the application-time model had ROC-AUC 0.7242 and PR-AUC 0.3262. The test set had 10,843 merchants, including 1,005 fraudsters.

## Measures

I report:

- PR-AUC
- ROC-AUC
- precision
- recall
- bad cases caught
- good cases dragged into review
- exact review count

PR-AUC is more useful than ROC-AUC for a 9.27% bad outcome because it focuses on the quality of the top-ranked cases. Accuracy is misleading because predicting all good would be 90.73% accurate. At the 5% operating point, precision and recall show the actual review trade-off.

## 5% review threshold

The threshold is the exact top 5% of test scores. The primary application-time model reviewed 5% of test cases. The output shows:

- bad cases caught
- recall
- precision
- good cases dragged into review
- score cutoff

The application-time model reviewed 542 cases (4.9986% of test), caught 268 of 1,005 fraudsters (recall 26.67%), and precision was 49.45%. It dragged 274 good merchants into review. The top-5% score cutoff was 0.765801.

The business gets a prioritized review queue and catches a share of fraudsters. It gives up fraudsters outside the top 5% and spends reviewer time on good merchants falsely selected.

## Hand rule

I tested `Age < training_5th_percentile`. The cutoff was learned from training data only. This is a transparent hand rule that a risk team could write. It is not a strong business rule unless it performs competitively.

The rule’s review count, recall, precision, bad caught, and good dragged are in `results/metrics.json`.

The training 5th-percentile age cutoff was 20.0. On test, `Age < 20` reviewed 399 cases (3.6798%), caught 37 of 1,005 fraudsters (recall 3.68%), and precision was 9.27%. It dragged 362 good merchants into review. The rule is much weaker than the model.

## What I do not trust

- The source project describes a fictional e-commerce company. The label provenance is not documented.
- The target `Fraudster` may mean merchant fraudulency, but the exact label-generation process is unknown.
- The order table is one order per merchant and may be post-onboarding behavior. It is excluded from the primary model.
- Merchant registration date, age, gender, device, and IP are application-time candidates, but the dataset does not prove that they were collected before the fraud label.
- `Registered_Device_ID` and `IP_Address` are nearly unique, so shared-device/IP behavior cannot be modeled reliably without a documented count window.
- The random stratified split is not a future-time test. A real deployment should use later applications.
- The 5% threshold is a capacity rule, not a calibrated probability.
- The model is a baseline. A real system needs cost-sensitive thresholds, expected loss, fairness checks, and human-review feedback.

## How to run

### 1. Download the project

#### Option A: Clone with Git

```powershell
git clone https://github.com/MAHANTHESHVINU/risk_scoring_merchant_fraud.git
cd risk_scoring_merchant_fraud
```

#### Option B: Download ZIP

1. Open https://github.com/MAHANTHESHVINU/risk_scoring_merchant_fraud
2. Click **Code**
3. Click **Download ZIP**
4. Extract the ZIP
5. Open PowerShell inside the extracted `risk_scoring_merchant_fraud` folder

### 2. Requirements

- Windows PowerShell
- Python 3.10 or newer
- Python packages: `pandas`, `numpy`, and `scikit-learn`

Install Python from https://www.python.org/downloads/ and enable **Add Python to PATH** during installation.

Check Python:

```powershell
python --version
```

Install the required packages:

```powershell
python -m pip install pandas numpy scikit-learn
```

### 3. Open the project folder

```powershell
cd C:\path\to\risk_scoring_merchant_fraud
```

Replace `C:\path\to\` with the actual location where the repository was cloned or extracted.

The project folder must contain:

```text
risk_scoring.py
README.md
data\
results\
assets\
```

The `data` folder must contain the input files:

```text
train_merchant.csv
train_order.csv
train_label.csv
```

### 4. Run the analysis

```powershell
python .\risk_scoring.py
```

The script:

- Loads the three input CSV files from `data\`
- Creates an 80/20 stratified train/test split
- Trains the application-time logistic regression model
- Trains the behavior/leakage comparison model
- Applies the exact top-5% review threshold
- Tests the `Age < 20` hand rule
- Prints the metrics and profile to the terminal

### 5. Generated output files

The script creates or updates:

- `data/sample_data.csv` — balanced 10,050-row inspection sample
- `results/profile.json` — dataset profile
- `results/metrics.json` — model, threshold, and hand-rule metrics
- `results/test_predictions.csv` — internal test predictions and review flags

The current script uses an internal 80/20 train/test split from the training CSV files. It does not use `test_merchant.csv`, `test_order.csv`, or `test.csv` because the external test files do not contain fraud labels.

To force a clean rerun and get newly generated output files, open PowerShell inside the project folder and delete the generated outputs:

```powershell
Remove-Item -LiteralPath .\data\sample_data.csv -Force
Remove-Item -LiteralPath .\results\profile.json -Force
Remove-Item -LiteralPath .\results\metrics.json -Force
Remove-Item -LiteralPath .\results\test_predictions.csv -Force
```

Alternatively, delete the entire `results` folder:

```powershell
Remove-Item -LiteralPath .\results -Recurse -Force
```

Then delete `data/sample_data.csv` separately and rerun:

```powershell
Remove-Item -LiteralPath .\data\sample_data.csv -Force
python .\risk_scoring.py
```

The script recreates `results/profile.json`, `results/metrics.json`, `results/test_predictions.csv`, and `data/sample_data.csv`.

Do not delete the input files:

- `data/train_merchant.csv`
- `data/train_order.csv`
- `data/train_label.csv`

The script needs those three files to run. The external test files `test_merchant.csv`, `test_order.csv`, and `test.csv` are not required by the current script.

## Source

- GitHub project repository: https://github.com/SumanthLazarus/Fraud-Detection-in-Ecommerce-Company-Complete-Project
- Dataset README: https://raw.githubusercontent.com/SumanthLazarus/Fraud-Detection-in-Ecommerce-Company-Complete-Project/master/README.md
