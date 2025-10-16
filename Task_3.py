# ==========================
# 1. Install dependencies
# ==========================
!pip install -q langchain langchain_groq gradio faiss-cpu sentence-transformers

# ==========================
# 2. Imports
# ==========================
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document
import gradio as gr
import os

# ==========================
# 3. Set API Key
# ==========================
os.environ["GROQ_API_KEY"] = "api-key here "   # 🔑 replace with your key

# ==========================
# 4. Initialize Groq LLM (✅ updated model)
# ==========================
llm = ChatGroq(
    model="llama-3.1-8b-instant",   # ✅ new model name
    temperature=0,
)

# ==========================
# 5. Create Sample Documents
# (replace this with PDF/Text loader if needed)
# ==========================
docs = [
    Document(page_content="LangChain is a framework for building applications powered by LLMs."),
    Document(page_content="Groq provides extremely fast inference for running large models."),
    Document(page_content="RAG stands for Retrieval-Augmented Generation, combining search with generation."),
]

# ==========================
# 6. Split & Embed
# ==========================
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
split_docs = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(split_docs, embeddings)

# ==========================
# 7. Create RetrievalQA Chain (modern)
# ==========================
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"   # simple but works; can switch to "map_reduce" if docs are big
)

# ==========================
# 8. Define chatbot function
# ==========================
def respond(message, history):
    try:
        response = qa.run(message)   # retrieval + generation
        return response
    except Exception as e:
        return f"Error: {str(e)}"

# ==========================
# 9. Launch Gradio Chatbot
# ==========================
demo = gr.ChatInterface(
    fn=respond,
    title="🧠 RAG-enabled LLaMA3 AI Agent",
    description="Ask anything — powered by Groq + LangChain + RAG"
)

demo.launch(share=True)
