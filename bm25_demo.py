
from rank_bm25 import BM25Okapi
from collections import defaultdict
import re

documents = [
    "payment timeout occurred",
    "payment was successful",
    "password reset failed",
    "ERR_PAY_1042 means gateway timeout",
    "refund requested by customer"
]

tokenized_docs = [
    doc.lower().split()
    for doc in documents
]

bm25 = BM25Okapi(tokenized_docs)

query = "payment timeout"

scores = bm25.get_scores(query.lower().split())

for doc, score in zip(documents, scores):
    print(round(score, 3), doc)