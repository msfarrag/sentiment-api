import pandas as pd
from sqlalchemy import create_engine, text

engine = create_engine("postgresql+psycopg://postgres:devpassword@localhost:5432/training")

q1 = """
SELECT target,
       COUNT(*) AS n,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
FROM tweets
GROUP BY target;
"""

q2 = """
WITH user_counts AS (
    SELECT username, COUNT(*) AS n_tweets
    FROM tweets
    GROUP BY username
)
SELECT username, n_tweets,
       RANK() OVER (ORDER BY n_tweets DESC) AS activity_rank
FROM user_counts
ORDER BY activity_rank
LIMIT 10;
"""

with engine.connect() as conn:
    print(pd.read_sql(text(q1), conn))
    print()
    print(pd.read_sql(text(q2), conn))