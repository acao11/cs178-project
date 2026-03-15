import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

proj_seed = 2026


df =pd.read_csv('diabetic_data.csv', na_values='?')

target_col = 'readmitted'

threshold = 0.4 * len(df)
df = df.dropna(thresh=len(df) - threshold, axis=1)

num_cols = df.select_dtypes(include=[np.number]).columns
category_cols  = df.select_dtypes(exclude=[np.number]).columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[category_cols] = df[category_cols].fillna(("Unknown"))

X_categorical = [c for c in category_cols if c not in [target_col]]
df_numeric = pd.get_dummies(df, columns= X_categorical)


#Whole Dataset
X = df_numeric.drop(columns=[target_col])
y = df_numeric[target_col]

#Split off Test Set
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state= proj_seed)

#Split Reamaining into Train and Validation Sets
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state= proj_seed)

train_data = pd.concat([X_train, y_train], axis=1)
val_data = pd.concat([X_val, y_val], axis=1)
test_data = pd.concat([X_test, y_test], axis=1)

train_data.to_csv('train_data.csv', index=False)
val_data.to_csv('val_data.csv', index=False)
test_data.to_csv('test_data.csv', index=False)