"""
Generate a SYNTHETIC (fake) credit card applicant dataset for Nepal.

Run:  python data/generate_dataset.py
Output: data/credit_card_applicants_raw.csv

Everything here is FAKE. Names are random, nagarita numbers are random.
The 'approved' column follows a clear pattern (income, balance, late payments,
past default, KYC status...) so a ML model can actually learn it.
After the target is made, we add MISSING values and some messy text/duplicates
so that we can practise data cleaning.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N = 6000

first_names_m = ["Ram", "Shyam", "Hari", "Bishal", "Sujan", "Prabin", "Rajesh", "Anil", "Suresh", "Kiran",
                 "Roshan", "Bikash", "Sandeep", "Nabin", "Aashutosh", "Priyanshu", "Shobhit", "Dipesh", "Manoj", "Sagar"]
first_names_f = ["Sita", "Gita", "Sandhya", "Anita", "Sunita", "Mina", "Rima", "Pooja", "Sabina", "Asmita",
                 "Kritika", "Manisha", "Binita", "Nirmala", "Samjhana", "Sarita", "Srijana", "Rojina", "Puja", "Laxmi"]
last_names = ["Sharma", "Adhikari", "Karki", "Thapa", "Shrestha", "Gurung", "Rai", "Limbu", "Bantawa", "Devkota",
              "Prasad", "Poudel", "Bhattarai", "Khadka", "Tamang", "Magar", "Basnet", "Acharya", "Neupane", "Joshi"]
districts = ["Kathmandu", "Lalitpur", "Bhaktapur", "Pokhara", "Chitwan", "Sindhuli", "Morang", "Sunsari",
             "Jhapa", "Butwal", "Dang", "Kaski", "Banke", "Dhanusha", "Makwanpur"]
district_p = np.array([20, 10, 6, 8, 7, 3, 6, 5, 5, 5, 4, 5, 4, 3, 3], dtype=float)
district_p /= district_p.sum()
banks = ["Nabil Bank", "NIC Asia Bank", "Global IME Bank", "Nepal Investment Mega Bank", "Siddhartha Bank",
         "Himalayan Bank", "Machhapuchchhre Bank", "Prabhu Bank", "Sanima Bank", "Everest Bank"]

# ---------------- basic KYC / personal info ----------------
gender = rng.choice(["Male", "Female"], N, p=[0.55, 0.45])
full_name = [
    f"{rng.choice(first_names_m if g == 'Male' else first_names_f)} {rng.choice(last_names)}" for g in gender
]
age = np.clip(rng.normal(34, 10, N).round(), 18, 70).astype(int)
# fake nagarita (citizenship) number: DD-DD-DD-DDDDD
nagarita_no = [
    f"{rng.integers(10, 77)}-{rng.integers(1, 33):02d}-{rng.integers(60, 82)}-{rng.integers(0, 99999):05d}"
    for _ in range(N)
]
marital_status = np.where(age < 24, rng.choice(["Single", "Married"], N, p=[0.9, 0.1]),
                          rng.choice(["Single", "Married", "Divorced"], N, p=[0.25, 0.68, 0.07]))
education = rng.choice(["SEE/Below", "+2", "Bachelor", "Master"], N, p=[0.12, 0.25, 0.48, 0.15])
district = rng.choice(districts, N, p=district_p)
dependents = np.clip(rng.poisson(1.6, N), 0, 6)
owns_home = rng.choice(["Yes", "No"], N, p=[0.45, 0.55])
kyc_verified = rng.choice(["Yes", "No"], N, p=[0.93, 0.07])

# ---------------- job + income (NPR per month) ----------------
employment_status = rng.choice(["Salaried", "Self-Employed", "Business Owner", "Student", "Unemployed", "Retired"],
                               N, p=[0.50, 0.15, 0.13, 0.08, 0.09, 0.05])
base_income = {"Salaried": 55000, "Self-Employed": 50000, "Business Owner": 90000,
               "Student": 12000, "Unemployed": 6000, "Retired": 25000}
income = np.array([base_income[e] for e in employment_status]) * rng.lognormal(0, 0.45, N)
income *= (1 + 0.12 * (pd.Series(education).map({"SEE/Below": 0, "+2": 1, "Bachelor": 2, "Master": 3}).values - 1))
income = (income / 500).round() * 500
occupation = np.select(
    [employment_status == "Salaried", employment_status == "Self-Employed", employment_status == "Business Owner"],
    [rng.choice(["Teacher", "Engineer", "Banker", "IT Professional", "Government Officer", "Nurse"], N),
     rng.choice(["Freelancer", "Driver", "Consultant", "Farmer"], N),
     rng.choice(["Retail Shop", "Trading", "Restaurant", "Agro Business"], N)],
    default="Not Applicable")
years_employed = np.where(np.isin(employment_status, ["Student", "Unemployed"]), 0,
                          np.clip(np.minimum(age - 20, rng.gamma(2.2, 3.0, N)), 0, 40).round(1))

# ---------------- bank details ----------------
bank_name = rng.choice(banks, N)
account_type = rng.choice(["Savings", "Current", "Salary"], N, p=[0.6, 0.12, 0.28])
account_age_years = np.clip(np.minimum(age - 17, rng.gamma(2.0, 2.5, N)), 0.2, 30).round(1)
avg_monthly_balance = (income * rng.lognormal(0.2, 0.8, N) * (1 + 0.04 * account_age_years)).round(-2)
existing_loans = np.clip(rng.poisson(0.8, N), 0, 4)
existing_loan_emi = (existing_loans * income * rng.uniform(0.05, 0.18, N)).round(-2)

# ---------------- credit history ----------------
late_payments_12m = np.clip(rng.poisson(1.0, N) + (rng.random(N) < 0.08) * rng.integers(2, 6, N), 0, 12)
credit_utilization = np.clip(rng.beta(2, 3.5, N), 0, 1).round(2)
previous_default = (rng.random(N) < (0.04 + 0.02 * late_payments_12m)).astype(int)
credit_limit_requested = np.clip((income * rng.uniform(1, 6, N) / 5000).round() * 5000, 20000, 1500000)

# ---------------- TARGET: approved (follows a clear pattern) ----------------
log_income = np.log(np.maximum(income, 3000) / 40000)
emi_ratio = existing_loan_emi / np.maximum(income, 3000)
limit_ratio = credit_limit_requested / (np.maximum(income, 3000) * 6)
score = (
    2.0 * log_income
    + 0.8 * np.log1p(avg_monthly_balance / 50000)
    + 0.10 * np.minimum(years_employed, 15)
    + 0.05 * account_age_years
    - 0.7 * late_payments_12m
    - 2.5 * previous_default
    - 2.0 * np.maximum(credit_utilization - 0.5, 0)
    - 3.0 * emi_ratio
    - 0.8 * limit_ratio
    + 0.3 * (owns_home == "Yes")
    + 0.3 * (education == "Master")
    - 3.0 * (kyc_verified == "No")
    - 1.0 * (age < 21)
    - 0.5 * (age > 60)
    - 1.0 * np.isin(employment_status, ["Unemployed"])
    + rng.normal(0, 0.6, N)
)
threshold = np.quantile(score, 0.55)       # about 45% get approved
approved = (score > threshold).astype(int)

df = pd.DataFrame({
    "customer_id": [f"CUST{100000 + i}" for i in range(N)],
    "full_name": full_name,
    "nagarita_no": nagarita_no,
    "gender": gender,
    "age": age,
    "marital_status": marital_status,
    "education": education,
    "district": district,
    "dependents": dependents,
    "owns_home": owns_home,
    "kyc_verified": kyc_verified,
    "employment_status": employment_status,
    "occupation": occupation,
    "years_employed": years_employed,
    "monthly_income_npr": income,
    "bank_name": bank_name,
    "account_type": account_type,
    "account_age_years": account_age_years,
    "avg_monthly_balance_npr": avg_monthly_balance,
    "existing_loans": existing_loans,
    "existing_loan_emi_npr": existing_loan_emi,
    "late_payments_12m": late_payments_12m,
    "credit_utilization": credit_utilization,
    "previous_default": previous_default,
    "credit_limit_requested_npr": credit_limit_requested,
    "approved": approved,
})

# ---------------- make it MESSY on purpose (for cleaning practice) ----------------
missing_rates = {
    "monthly_income_npr": 0.04, "avg_monthly_balance_npr": 0.06, "years_employed": 0.05,
    "education": 0.03, "marital_status": 0.02, "account_age_years": 0.04,
    "credit_utilization": 0.05, "late_payments_12m": 0.03, "occupation": 0.03,
    "district": 0.02, "nagarita_no": 0.01,
}
for col, rate in missing_rates.items():
    df.loc[rng.random(N) < rate, col] = np.nan

# inconsistent text (extra spaces / different case)
idx = rng.choice(N, 120, replace=False)
df.loc[idx, "gender"] = df.loc[idx, "gender"].str.upper()
idx = rng.choice(N, 80, replace=False)
df.loc[idx, "gender"] = " " + df.loc[idx, "gender"].astype(str).str.lower() + " "

# a few duplicate rows
df = pd.concat([df, df.sample(60, random_state=1)], ignore_index=True)
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

out = Path(__file__).parent / "credit_card_applicants_raw.csv"
df.to_csv(out, index=False)
print(f"Saved {out}  shape={df.shape}")
print("Approval rate:", round(df["approved"].mean(), 3))
print("Missing values per column:\n", df.isna().sum()[df.isna().sum() > 0])