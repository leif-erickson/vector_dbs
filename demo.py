import os
import requests
import pandas as pd
import numpy as np
import lancedb
from sentence_transformers import SentenceTransformer
import psycopg2
from psycopg2.extensions import register_adapter, AsIs

# Register numpy adapter for psycopg2
def adapt_numpy_float64(numpy_float64):
    return AsIs(numpy_float64)
register_adapter(np.float64, adapt_numpy_float64)

# Constants
DATASET_URL = "https://raw.githubusercontent.com/openai/openai-cookbook/main/examples/data/AG_news_samples.csv"
DATASET_FILE = "AG_news_samples.csv"
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
LANCEDB_PATH = "./lancedb"
PG_CONN_STR = "dbname=vectordb user=postgres password=password host=localhost port=5432"

# Download dataset if not exists
if not os.path.exists(DATASET_FILE):
    response = requests.get(DATASET_URL)
    with open(DATASET_FILE, 'wb') as f:
        f.write(response.content)
    print("Dataset downloaded.")

# Load data
df = pd.read_csv(DATASET_FILE)
df['text'] = df['title'] + ": " + df['description']  # Combine for embedding
print(f"Loaded {len(df)} samples.")

# Generate embeddings
model = SentenceTransformer(EMBEDDING_MODEL)
embeddings = model.encode(df['text'].tolist())
df['vector'] = embeddings.tolist()
print("Embeddings generated.")

# --- LanceDB Setup ---
db = lancedb.connect(LANCEDB_PATH)
table_name = "news"
if table_name in db.table_names():
    db.drop_table(table_name)
table = db.create_table(table_name, data=[
    {"vector": vec, "title": row['title'], "description": row['description'], "label": row['label']}
    for _, row in df.iterrows() for vec in [row['vector']]
])
print("Data inserted into LanceDB.")

# --- pgvector Setup ---
conn = psycopg2.connect(PG_CONN_STR)
cur = conn.cursor()
cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
cur.execute("DROP TABLE IF EXISTS news;")
cur.execute("""
    CREATE TABLE news (
        id SERIAL PRIMARY KEY,
        vector VECTOR(384),
        title TEXT,
        description TEXT,
        label TEXT
    );
""")
for _, row in df.iterrows():
    cur.execute(
        "INSERT INTO news (vector, title, description, label) VALUES (%s, %s, %s, %s);",
        (row['vector'], row['title'], row['description'], row['label'])
    )
conn.commit()
print("Data inserted into pgvector.")

# --- Sample Query ---
query_text = "latest sports news"
query_vec = model.encode([query_text])[0]

# LanceDB query
results_lance = table.search(query_vec).limit(3).to_list()
print("\nLanceDB Top 3 Results:")
for res in results_lance:
    print(f"Title: {res['title']}, Label: {res['label']}, Score: {res['_distance']}")

# pgvector query
cur.execute("SELECT title, label, vector <-> %s AS distance FROM news ORDER BY distance LIMIT 3;", (query_vec.tolist(),))
results_pg = cur.fetchall()
print("\npgvector Top 3 Results:")
for res in results_pg:
    print(f"Title: {res[0]}, Label: {res[1]}, Distance: {res[2]}")

# Cleanup
cur.close()
conn.close()