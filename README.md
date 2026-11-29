# Credit Card Approval System

A beginner-friendly ML project: predict whether a credit card application is **Approved** or **Rejected**.

**Team:** Shobhit (lead / reviewer), Sandhya, Priyanshu, Aashutosh

> All data is **synthetic (fake)**. Names and nagarita numbers are random. Do not use real people's data.

## Folder structure

```
credit-card-approval/
├── data/
│   ├── generate_dataset.py              <- creates the fake dataset
│   ├── credit_card_applicants_raw.csv   <- raw data (with missing values, duplicates, messy text)
│   └── clean_data.csv                   <- created by the notebook after cleaning
├── notebooks/
│   └── credit_card_approval.ipynb       <- cleaning + EDA + charts + 4 models + best model
├── models/
│   ├── best_model.joblib                <- saved model (created by notebook)
│   └── model_info.json                  <- feature names, scores
├── backend/
│   └── main.py                          <- FastAPI (the API)
├── frontend/
│   ├── index.html                       <- form
│   ├── style.css
│   └── app.js                           <- calls the API
├── requirements.txt
├── .gitignore
├── README.md
└── TEAM_GUIDE.md                        <- task split + git steps
```

## Dataset columns

| Group | Columns |
|---|---|
| KYC | full_name, nagarita_no, gender, age, marital_status, education, district, dependents, owns_home, kyc_verified |
| Job | employment_status, occupation, years_employed, monthly_income_npr |
| Bank | bank_name, account_type, account_age_years, avg_monthly_balance_npr, existing_loans, existing_loan_emi_npr |
| Credit | late_payments_12m, credit_utilization, previous_default, credit_limit_requested_npr |
| Target | **approved** (1 = approved, 0 = rejected) |

`customer_id`, `full_name` and `nagarita_no` are identity fields. They are **not** used by the model.

Missing values (about 2-6% in many columns), duplicate rows and messy gender text are added on purpose, so you can practise cleaning.

## How the model was chosen

We trained 4 models and compared them on the **validation** set:

| Model | Val ROC-AUC |
|---|---|
| Gradient Boosting (best) | 0.962 |
| Logistic Regression | 0.959 |
| Random Forest | 0.948 |
| Decision Tree | 0.902 |

Final **test** score of Gradient Boosting: about 91% accuracy, ROC-AUC 0.974.
(Numbers can change slightly if you re-run with a different library version.)

## Setup (first time)

```bash
# 1) go into the project folder
cd credit-card-approval

# 2) create virtual environment
python -m venv venv

# 3) activate it
#   Windows:   venv\Scripts\activate
#   Mac/Linux: source venv/bin/activate

# 4) install packages
pip install -r requirements.txt
```

## Run it

```bash
# (optional) make a fresh dataset
python data/generate_dataset.py

# open the notebook in VS Code and press "Run All"
# (choose the Python kernel from your venv)
# -> it creates data/clean_data.csv and models/best_model.joblib

# start the API from the project root
uvicorn backend.main:app --reload
```

Then open:
- http://127.0.0.1:8000/docs - test the API in the browser
- http://127.0.0.1:8000/app/ - the form (frontend)

> If you see a scikit-learn version warning when starting the API, just re-run the notebook once. It re-saves the model with your version.

## API

| Method | URL | What it does |
|---|---|---|
| GET | `/health` | check the API and model name |
| GET | `/options` | dropdown values for the form |
| POST | `/predict` | send applicant data, get decision + probability |

Example response:

```json
{
  "applicant": "Shobhit Devkota",
  "approved": true,
  "decision": "APPROVED",
  "approval_probability": 0.9892,
  "reason": "Profile looks healthy for this credit limit.",
  "model_used": "Gradient Boosting"
}
```

## How frontend and backend connect

1. You fill the form in `frontend/index.html`.
2. `app.js` sends the form as JSON using `fetch()` to `POST /predict`.
3. `backend/main.py` checks the data (Pydantic), runs the saved model, returns JSON.
4. `app.js` shows the result on the page.

See `TEAM_GUIDE.md` for who does what and the Git steps.
