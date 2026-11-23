import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# load the dataset
df = pd.read_csv('../SuperSMS/super_sms_dataset.csv', encoding='latin-1')
print(f"loaded data, initial shape: {df.shape}")

sms_col = 'SMSes'
label_col = 'Labels'

# remove entries that are empty, or have missing label/message content
df = df[df[sms_col] != '']
df = df.dropna(subset=[sms_col])
df = df.dropna(subset=[label_col])

# remove duplicate entries
df = df.drop_duplicates(subset=[sms_col])

# strip leading and trailing whitespace and convert to lowercase
df[sms_col] = df[sms_col].astype(str).str.strip().str.lower()

print(f"Shape after removing duplicates, empty entries, and unlabelled samples: {df.shape}")

# pandas converts the numbers from label column into float, so cast float back to integers
df[label_col] = df[label_col].astype(int)

print("split data")
# create the training/validation/test sets (use 60/20/20 stratified split)
# first split into train+val and test
train_val_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df[label_col]
)
print("created train+val and test sets")
# split into train and val sets
train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.25,
    random_state=42,
    stratify=train_val_df[label_col]
)

columns_names = [sms_col, label_col]

clean_train = train_df[columns_names]
clean_val = val_df[columns_names]
clean_test = test_df[columns_names]
print("created all sets, export to csv")
# export to CSV files
clean_train.to_csv('train_dataset.csv', index=False)
clean_val.to_csv('val_dataset.csv', index=False)
clean_test.to_csv('test_dataset.csv', index=False)