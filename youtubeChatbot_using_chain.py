import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from the local .env file
load_dotenv()

# Set the Hugging Face API Token environment variable
os.environ["HF_TOKEN"] = os.getenv("HUGGINGFACE_ACCESS_TOKEN", "")

# Initialize the Hugging Face Endpoint model (OpenAI-compatible / open-source LLM)
endpoint = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b"
)
# Wrap the endpoint as a Chat model to support conversational interface
llm = ChatHuggingFace(llm=endpoint)

# Step 1: Document Ingestion (Fetching YouTube Transcript)
# Target YouTube video ID to fetch transcript for
video_id = "Gfr50f6ZBvo"
transcript = ""
  
try:
    # Instantiate the YouTube Transcript API client
    api = YouTubeTranscriptApi()
    
    # Fetch transcript snippets in English
    fetched = api.fetch(video_id, languages=["en"])

    # Combine all individual text snippets into a single continuous string
    transcript = " ".join(snippet.text for snippet in fetched)
    print(f"--- Fetched {len(fetched)} transcript snippets ---")
  
except (TranscriptsDisabled, NoTranscriptFound) as e:
    # Gracefully catch errors if captions are disabled or unavailable
    print(f"No captions available for this video: {e}")

# Step 1.2: Document Chunking (Text Splitting)
# Define a character splitter to divide transcript into smaller, readable chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
# Convert the plain transcript string into a list of Document objects
chunks = text_splitter.create_documents([transcript])

# Step 1.3: Embeddings Generation & Vector Store Indexing
# Load a pre-trained sentence-transformer embedding model
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Generate embeddings for all document chunks and store them in a FAISS vector store
vector_store = FAISS.from_documents(chunks, embedding_model)

# Step 2: Retrieval Setup
# Convert the FAISS database into a retriever that fetches top 3 similar chunks
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Step 3: Prompt Template & Document Formatting
# Define a system prompt constraint to enforce answering only from the transcript
prompt = PromptTemplate(
    template="""
    You are a helpful assistant.
    Answer ONLY from the provided transcript context.
    If the context is insufficient, just say you don't know.
    Context: {context}
    Question: {question}
    """,
    input_variables=["context", "question"]
)

# Helper function to merge the page_content of all retrieved docs into one string
def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


# Step 4: Chain Assembly and Execution
# Combine document retrieval/formatting and query passing in parallel
parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

# StrOutputParser formats the final LLM output message directly as a string
parser = StrOutputParser()

# Assemble the complete RAG pipeline using LangChain Expression Language (LCEL)
main_chain = parallel_chain | prompt | llm | parser

# Invoke the chain with a question and print the generated answer
print(main_chain.invoke('Can you summarize the video'))
