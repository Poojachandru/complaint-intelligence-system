import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# 1. LOAD THE DATA
# ----------------------------
df = pd.read_csv("data/complaints.csv")

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATA SUMMARY =====")
print(df.info())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# ----------------------------
# 2. CLEAN THE DATA
# ----------------------------

# Remove rows where complaint_text is missing
df = df.dropna(subset=["complaint_text"])

# Reset index after dropping rows
df = df.reset_index(drop=True)

print("\n===== CLEANED DATA =====")
print(df.head())

# ----------------------------
# 3. ADD NEW FEATURES
# ----------------------------

# Text length for visualization
df["text_length"] = df["complaint_text"].apply(len)

# ----------------------------
# 4. VISUALIZATIONS
# ----------------------------

# Set style
sns.set(style="whitegrid")

# --- A. Count of complaints per product ---
plt.figure(figsize=(8,5))
sns.countplot(y=df["product"])
plt.title("Number of Complaints per Product")
plt.xlabel("Count")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("charts/complaints_per_product.png")
plt.show()

# --- B. Count of complaints per company ---
plt.figure(figsize=(8,5))
sns.countplot(y=df["company"])
plt.title("Number of Complaints per Company")
plt.xlabel("Count")
plt.ylabel("Company")
plt.tight_layout()
plt.savefig("charts/complaints_per_company.png")
plt.show()

# --- C. Distribution of complaint text length ---
plt.figure(figsize=(8,5))
sns.histplot(df["text_length"], bins=10, kde=True)
plt.title("Distribution of Complaint Text Length")
plt.xlabel("Text Length (characters)")
plt.tight_layout()
plt.savefig("charts/text_length_distribution.png")
plt.show()
