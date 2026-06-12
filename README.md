# YouTube RAG Chatbot

An advanced Retrieval-Augmented Generation (RAG) system built with LangChain that extracts transcripts from YouTube videos, embeds and stores them in a FAISS vector database, and allows users to query the content using open-source Large Language Models (LLMs) via the HuggingFace Hub.

This repository features two implementations of the pipeline:
1. **`chatbot.py`**: A step-by-step procedural RAG workflow.
2. **`youtubeChatbot_using_chain.py`**: A streamlined implementation utilizing **LangChain Expression Language (LCEL)** chains.

---

## Architecture Flow

```mermaid
graph TD
    A[YouTube Video ID] -->|youtube-transcript-api| B(Plain Text Transcript)
    B -->|RecursiveCharacterTextSplitter| C(Text Chunks)
    C -->|HuggingFaceEmbeddings all-MiniLM-L6-v2| D(FAISS Vector Store)
    E[User Query] -->|Similarity Search| D
    D -->|Top 3 Chunks| F[Context Formatter]
    F -->|Context + Query| G[Prompt Template]
    G -->|Formatted Prompt| H[HuggingFace Chat LLM]
    H -->|StrOutputParser| I[Final Printed Answer]
```

---

## Key Features

- **Automated Caption Extraction**: Fetches transcripts programmatically using the `youtube-transcript-api`.
- **Smart Chunking**: Splits large transcripts into 1,000-character segments with a 200-character overlap to preserve semantic context across chunk boundaries.
- **Local Embeddings**: Generates dense vector embeddings locally using the HuggingFace `all-MiniLM-L6-v2` model.
- **Fast Vector Retrieval**: Employs FAISS (Facebook AI Similarity Search) to retrieve the top 3 most relevant context blocks.
- **Declarative Pipeline**: Employs LangChain Expression Language (LCEL) in the chain-based version to build a declarative, readable pipeline.

---

## Prerequisites

Ensure you have the following installed on your system:
- **Python 3.10 or higher**
- A **HuggingFace Access Token** (with permissions to access public endpoint models). Get one from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

---

## Installation & Setup

Follow these steps to set up and run the project locally:

### 1. Set Up Virtual Environment

Create and activate a virtual environment to manage dependencies:

**On Windows:**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

Install the required Python libraries inside your active virtual environment:

```bash
pip install python-dotenv youtube-transcript-api langchain-classic langchain-huggingface faiss-cpu langchain-community langchain-core
```

### 3. Configure Environment Variables

Create a file named `.env` in the root of the project directory and add your HuggingFace token:

```env
HUGGINGFACE_ACCESS_TOKEN="your_huggingface_access_token_here"
```

---

## Execution Guide

You can run either implementation of the chatbot using the following commands:

### Running the Procedural Version
This script runs the RAG steps sequentially:
```bash
python chatbot.py
```

### Running the LCEL Chain Version
This script runs the pipeline constructed with LangChain Expression Language:
```bash
python youtubeChatbot_using_chain.py
```

---

## Code Structure & Pipeline Steps

### 1. Document Ingestion
The system takes a YouTube video ID (e.g., `Gfr50f6ZBvo`) and downloads the English transcript using `YouTubeTranscriptApi`.

### 2. Text Splitting & Chunking
The raw transcript text is split into chunks of `1000` characters with a `200` character overlap using `RecursiveCharacterTextSplitter`. This ensures that the model is provided with concise, focused context segments instead of a massive block of text.

### 3. Vector Embeddings & Database Indexing
The chunks are encoded into 384-dimensional dense vectors using HuggingFace's `all-MiniLM-L6-v2` and indexed inside a FAISS vector database.

### 4. Retrieval & Formatting
When a user asks a question, the vector store performs a similarity search to fetch the top 3 matching chunks. These chunks are formatted into a single cohesive string.

### 5. LLM Synthesis & Generation
The formatted context and question are injected into a prompt template, which is sent to the LLM (e.g., `openai/gpt-oss-120b`). The output is parsed into a clean string and displayed to the user.
