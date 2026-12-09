import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv('data/telco_churn.csv')

print("=" * 60)
print("1. Dataset Shape (Rows, Columns):", df.shape)
print("2. Duplicate Rows:", df.duplicated().sum())
print("3. Direct Null Values:", df.isnull().sum().sum())

# Check hidden whitespace values in TotalCharges
blank_charges = df[df['TotalCharges'].astype(str).str.strip() == '']
print(f"4. Rows with blank TotalCharges: {len(blank_charges)} (tenure = {blank_charges['tenure'].unique().tolist()})")

print("\n" + "=" * 60)
print("5. Target Class Balance (Churn):")
churn_pct = df['Churn'].value_counts(normalize=True) * 100
for k, v in churn_pct.items():
    print(f"   - {k}: {v:.2f}% ({df['Churn'].value_counts()[k]} customers)")

# Temporary copy for exploratory visualization
df_eda = df.copy()
df_eda['TotalCharges'] = pd.to_numeric(df_eda['TotalCharges'], errors='coerce')

print("\n" + "=" * 60)
print("6. Churn Rate (%) by Contract Type:")
print((df_eda.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)).round(2))

print("\n7. Churn Rate (%) by Internet Service:")
print((df_eda.groupby('InternetService')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)).round(2))

print("\n8. Mean Tenure, MonthlyCharges, and TotalCharges by Churn:")
print(df_eda.groupby('Churn')[['tenure', 'MonthlyCharges', 'TotalCharges']].mean().round(2))

# Generate and save EDA figures
sns.set_theme(style="whitegrid")

# Figure 1: Target Class Distribution
plt.figure(figsize=(6, 4))
ax = sns.countplot(data=df_eda, x='Churn', hue='Churn', palette=['#2ecc71', '#e74c3c'], legend=False)
plt.title('Customer Churn Distribution (Class Imbalance)', fontsize=12, fontweight='bold')
plt.xlabel('Churn')
plt.ylabel('Number of Customers')
for p in ax.patches:
    height = p.get_height()
    ax.annotate(f'{int(height)}\n({height/len(df_eda)*100:.1f}%)',
                (p.get_x() + p.get_width() / 2., height),
                ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig('assets/01_churn_distribution.png', dpi=300)
plt.close()

# Figure 2: Churn by Contract Type & Internet Service
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.countplot(data=df_eda, x='Contract', hue='Churn', palette=['#2ecc71', '#e74c3c'], ax=axes[0])
axes[0].set_title('Churn by Contract Type', fontweight='bold')
axes[0].set_ylabel('Customers')

sns.countplot(data=df_eda, x='InternetService', hue='Churn', palette=['#2ecc71', '#e74c3c'], ax=axes[1])
axes[1].set_title('Churn by Internet Service', fontweight='bold')
axes[1].set_ylabel('Customers')

plt.tight_layout()
plt.savefig('assets/02_churn_by_contract_internet.png', dpi=300)
plt.close()

# Figure 3: Tenure & Monthly Charges KDE Distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.kdeplot(data=df_eda, x='tenure', hue='Churn', fill=True, palette=['#2ecc71', '#e74c3c'], ax=axes[0])
axes[0].set_title('Tenure Distribution by Churn', fontweight='bold')
axes[0].set_xlabel('Tenure (Months)')

sns.kdeplot(data=df_eda, x='MonthlyCharges', hue='Churn', fill=True, palette=['#2ecc71', '#e74c3c'], ax=axes[1])
axes[1].set_title('Monthly Charges Distribution by Churn', fontweight='bold')
axes[1].set_xlabel('Monthly Charges ($)')

plt.tight_layout()
plt.savefig('assets/03_numerical_distributions.png', dpi=300)
plt.close()

print("\n" + "=" * 60)
print("EDA complete. 3 figures saved successfully inside assets/.")
