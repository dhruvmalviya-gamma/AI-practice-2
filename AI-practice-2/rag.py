from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import tiktoken
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)

docs = {
    "refunds": "Refunds are allowed within 30 days. Products must be unused.",
    "passwords": "Reset passwords using registered email. Reset links expire in 15 minutes.",
    "shipping": "Standard shipping takes 3 to 5 days. Express takes 1 day.",
    "payments": "We accept UPI and credit cards. Failed payments are reversed within 7 days.",
    "accounts": "Account deletion takes 14 days. Enable 2FA from security settings."
}

Path("docs").mkdir(exist_ok=True)

for name, text in docs.items():
    Path(f"docs/{name}.md").write_text(
        f"# {name.title()}\n\n" + text
    )

documents = [
    Document(
        page_content=p.read_text(),
        metadata={"source": p.name}
    )
    for p in Path("docs").glob("*.md")
]
encoder = tiktoken.get_encoding("cl100k_base")

def tokens(text):
    return len(encoder.encode(text))


def build_index(size=100):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=int(size * 0.2),
        length_function=tokens,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = (
        splitter.split_documents(documents)
        if size else documents
    )

    vectors = embeddings.embed_documents(
        [c.page_content for c in chunks]
    )

    return [
        (c.page_content, np.array(v), c.metadata)
        for c, v in zip(chunks, vectors)
    ]


index = build_index()

print("Chunk count:", len(index))
print("Sample text:", index[0][0])
print("Sample vector:", index[0][1][:5])
print("Sample metadata:", index[0][2])

def cosine(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def retrieve(question, index, k=2):

    qv = np.array(embeddings.embed_query(question))

    ranked = sorted(
        index,
        key=lambda c: cosine(qv, c[1]),
        reverse=True
    )

    return ranked[:k]


questions = [
    "Can I get my money back?",
    "I forgot my password.",
    "When will my order arrive?",
    "Can I pay using UPI?",
    "How long does account deletion take?"
]

for q in questions:
    hits = retrieve(q, index)

    print("\nQuestion:", q)
    print("Best match:", hits[0][2]["source"])

# prompt = ChatPromptTemplate.from_template("""
# Answer using ONLY the provided context.

# Cite the source filename for every factual claim.
# If the context does not contain the answer,
# say "I don't know based on the available documents."

# Context:
# {context}

# Question:
# {question}
# """)

# chain = prompt | llm


# def answer(question, index):

#     hits = retrieve(question, index)

#     context = "\n\n".join(
#         f"[{metadata['source']}]\n{text}"
#         for text, vector, metadata in hits
#     )

#     return chain.invoke({
#         "context": context,
#         "question": question
#     }).content


# print(answer("What is the refund period?", index))

# print(answer("Who is the CEO?", index))

eval_data = [
    ("Can I get my money back?", "refunds.md"),
    ("What is the refund deadline?", "refunds.md"),
    ("I forgot my password", "passwords.md"),
    ("When does the reset link expire?", "passwords.md"),
    ("When will my order arrive?", "shipping.md"),
    ("How fast is express delivery?", "shipping.md"),
    ("Can I pay using UPI?", "payments.md"),
    ("My payment failed. When will I get my money?", "payments.md"),
    ("How do I enable 2FA?", "accounts.md"),
    ("How long does account deletion take?", "accounts.md"),
]

def evaluate(index, k=4):
    hits = 0

    for question, expected in eval_data:

        results = retrieve(question, index, k=k)

        sources = [r[2]["source"] for r in results]

        if expected in sources:
            hits += 1

    return hits / len(eval_data)

chunks = [
    Document(
        page_content=text,
        metadata=metadata.copy()
    )
    for text, vector, metadata in index
]
# Assign unique IDs for RRF
for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = str(i)

# Vector search
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

vector_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# Keyword search
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

from collections import defaultdict


def hybrid_retrieve(query, k=3, c=60):

    vector_docs = vector_retriever.invoke(query)
    keyword_docs = bm25_retriever.invoke(query)

    scores = defaultdict(float)
    documents = {}

    for ranking in [vector_docs, keyword_docs]:

        for rank, doc in enumerate(ranking, start=1):

            doc_id = doc.metadata["chunk_id"]

            scores[doc_id] += 1 / (c + rank)
            documents[doc_id] = doc

    ranked = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [documents[i] for i in ranked[:k]]

query = "ERR_PAY_1042"

print("Vector search:")
for doc in vector_retriever.invoke(query):
    print(doc.metadata["source"])

print("\nHybrid search:")
for doc in hybrid_retrieve(query):
    print(doc.metadata["source"])