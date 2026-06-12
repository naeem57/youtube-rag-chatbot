import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Set HF_TOKEN using the value loaded from .env
os.environ["HF_TOKEN"] = os.getenv("HUGGINGFACE_ACCESS_TOKEN", "")

endpoint = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b"
)
llm = ChatHuggingFace(llm=endpoint)

#step 1: Indexing(Document ingestion)
video_id = "Gfr50f6ZBvo"

try:
    # v1.x API: instantiate and call fetch()
    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id, languages=["en"])

    # Flatten to plain text
    transcript = " ".join(snippet.text for snippet in fetched)
    print(f"--- Fetched {len(fetched)} transcript snippets ---")
    # print(transcript)

except (TranscriptsDisabled, NoTranscriptFound) as e:
    print(f"No captions available for this video: {e}")

#step 1.2: Indexing (Text Splitting and Chunking)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap=200
)
chunks = text_splitter.create_documents([transcript])

# print(len(chunks))
# print(chunks[0].page_content)

#step 1.3: Indexing (embedding generation and storing in vectorstore)
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store= FAISS.from_documents(chunks,embedding_model)
# print(vector_store.index_to_docstore_id)
# print(vector_store.get_by_ids(['32e73663-178b-48ca-b0c0-fd6137cc0ff6']))

# Step 2 - Retrieval
retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k":3})
# print(retriever.invoke("what is deep mind")[0].page_content)

# Step 3- Augmentation
prompt = PromptTemplate(
    template="""
    You are a helpful assistant.
    Answer ONLY from the provided transcript context.
    If the context is insufficient, just say you don't know.
    Context: {context}
    Question: {question}
    """,
    input_variables=["context","question"]
)
question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs    = retriever.invoke(question)
# print(retrieved_docs)

# 1. Join the page_content of all retrieved Document objects into a single string
# - `doc.page_content`: retrieves the raw text of the document chunk.
# - `for doc in retrieved_docs`: iterates through the list of retrieved documents.
# - `"\n\n".join(...)`: merges them into one string, separating each block by two newlines.
context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

# 2. Format the template by injecting the context and the question
# - `prompt.invoke(...)`: compiles the PromptTemplate into a concrete StringPromptValue.
# - `{"context": context_text, "question": question}`: dictionary containing values for the placeholder variables.
final_prompt = prompt.invoke({"context": context_text, "question": question})
# print(final_prompt)

#step 4: Generation
answer = llm.invoke(final_prompt)
print(answer.content)