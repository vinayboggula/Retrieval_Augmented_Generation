from pydoc import doc
import re

from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# embedding model for semantic search
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# tokenizer and model for response generation
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

# check if GPU is available and move the model to the appropriate device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# documents to be indexed for semantic search and ingested into the RAG pipeline
documents = [
    "RAG combines retrieval and generation.",
    "It reduces hallucinations using external data.",
    "FAISS enables fast similarity search.",
    "Embeddings represent semantic meaning.",
    "RAG improves LLM accuracy."
]

# embed the documents
doc_embeddings = embed_model.encode(documents)

# create a FAISS index for semantic search
index = faiss.IndexFlatL2(doc_embeddings.shape[1])

# add the document embeddings to the index
index.add(np.array(doc_embeddings).astype('float32'))


# function for vector similarity search
def semantic_search(query_embedding, top_k=3):
    distances, indices = index.search(query_embedding, top_k)
    return indices


# basic test of the semantic search function
query_embedding = embed_model.encode(["What is RAG?"]).astype('float32')
retrieved_indices = semantic_search(query_embedding)

# prompt template for generating responses based on the question and retrieved context
prompt_template = PromptTemplate(
    input_variables=["question", "context"],
    template="Question: {question}\nContext: {context}\nAnswer:"
)

# store conversation history in memory for context in subsequent interactions
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=False
)

# function to handle the chat interaction, including semantic search and response generation


def chat(question):
    # encode the question to get its embedding
    query_embedding = embed_model.encode([question]).astype("float32")
    # retrieve the indices of the most relevant documents based on the question embedding
    retrieved_indices = semantic_search(query_embedding)

    # construct the context from the retrieved documents
    context_texts = [documents[i] for i in retrieved_indices[0]]
    context = "\n".join(context_texts)

    chat_history = memory.load_memory_variables({}).get("chat_history", "")

    # create the prompt by formatting the template with the question and retrieved context
    prompt = prompt_template.format(
        question=question,
        context=context
    )

    # encode the prompt and generate a response using the language model
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # generate a response from the model
    outputs = model.generate(
        inputs,
        max_new_tokens=80,
        pad_token_id=tokenizer.eos_token_id
    )

    # decode the generated response and skip special tokens
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # add the user question and AI response to the conversation memory
    memory.chat_memory.add_user_message(question)
    memory.chat_memory.add_ai_message(response)

    return response


# test the chat function with example questions
print(chat("What is RAG?"))
print(chat("How does retrieval help LLMs?"))
