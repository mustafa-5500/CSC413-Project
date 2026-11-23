import pandas as pd
from sklearn.model_selection import train_test_split

# load the dataset
df = pd.read_csv('../SuperSMS/super_sms_dataset.csv', encoding='latin-1')

sms_col = 'SMSes'
label_col = 'Labels'

# remove entries with missing label/message content
df = df.dropna(subset=[sms_col])
df = df.dropna(subset=[label_col])

# strip leading and trailing whitespace and convert to lowercase
df[sms_col] = df[sms_col].astype(str).str.strip().str.lower()

# remove entries with empty messages 
df = df[df[sms_col] != '']

# remove duplicate entries
df = df.drop_duplicates(subset=[sms_col])

# pandas converts the numbers from label column into float, so cast float back to integers
df[label_col] = df[label_col].astype(int)

# create the training/validation/test sets (use 60/20/20 stratified split)
# first split into train+val and test
train_val_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df[label_col]
)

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

# export to CSV files
clean_train.to_csv('train_dataset.csv', index=False)
clean_val.to_csv('val_dataset.csv', index=False)
clean_test.to_csv('test_dataset.csv', index=False)
