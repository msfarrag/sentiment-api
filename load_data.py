import pandas as pd
from sqlalchemy import create_engine

columns = ["target", "tweet_id", "date", "query", "username", "text"]
df = pd.read_csv("data/training.1600000.processed.noemoticon.csv", names=columns, encoding="latin-1")
print(f"Read {len(df)} rows from the CSV")

df = df.sample(100_000, random_state=42)

engine = create_engine("postgresql+psycopg://postgres:devpassword@localhost:5432/training")
df.to_sql("tweets", engine, if_exists="replace", index=False)
print(f"Loaded {len(df)} rows into Postgres")