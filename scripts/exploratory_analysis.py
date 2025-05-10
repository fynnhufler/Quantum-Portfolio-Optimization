import pandas as pd

df = pd.read_json('./data/input.json')

print(df["data"].keys.unique())