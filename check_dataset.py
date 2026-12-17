import pandas as pd
data=pd.read_csv("amazon_reviews.csv")
print("DATASET SHAPE:",data.shape)
print("\nCOLUMN NAMES:",data.columns.tolist())
print("\nFirst five Reviews:",data.head())
print("\nMissing Values:",data.isnull().sum())