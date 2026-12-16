
import streamlit as st
import pypdf
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from groq import Groq


# =========================================================
# 1. STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF RAG Assistant")
st.write(
    "Upload a PDF document and ask questions based strictly "
    "on its content using Retrieval-Augmented Generation."
)


# =========================================================
# 2. LOAD EMBEDDING MODEL (CACHED)
# =========================================================

@st.cache_resource
def load_embedding_model():
    """
    Load the Sentence Transformer model only once.
    Caching avoids loading the model repeatedly.
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


# =========================================================
# 3. PDF TEXT EXTRACTION
# =========================================================

def extract_pdf_text(pdf_bytes):
    """
    Extract text page by page from the uploaded PDF.

    Empty or scanned pages are skipped.
    Each page's text is labeled with its page number.
    """

    pdf_reader = pypdf.PdfReader(
        __import__("io").BytesIO(pdf_bytes)
    )

    pages_text = []

    for page_number, page in enumerate(
        pdf_reader.pages, start=1
    ):

        try:
            text = page.extract_text()

            # Skip empty or scanned pages
            if not text or not text.strip():
                continue

            pages_text.append(
                f"[Page {page_number}]\n{text.strip()}"
            )

        except Exception:
            # Continue processing if an individual page fails
            continue

    return pages_text


# =========================================================
# 4. TEXT CHUNKING
# =========================================================

def split_text_into_chunks(
    pages_text,
    chunk_size=800,
    overlap=100
):
    """
    Split extracted PDF text into overlapping chunks.

    Chunk size: 800 characters
    Overlap: 100 characters

    Page labels are preserved in every chunk.
    """

    chunks = []

    for page_text in pages_text:

        # Separate page label from actual content
        lines = page_text.split("\n", 1)

        page_label = lines[0]

        if len(lines) < 2:
            continue

        content = lines[1].strip()

        start = 0

        while start < len(content):

            end = start + chunk_size

            chunk_content = content[start:end].strip()

            if chunk_content:
                chunk = f"{page_label}\n{chunk_content}"
                chunks.append(chunk)

            # Move forward while maintaining overlap
            start += chunk_size - overlap

    return chunks


# =========================================================
# 5. CREATE FAISS VECTOR INDEX (CACHED)
# =========================================================

@st.cache_resource(show_spinner="Processing PDF and creating vector index...")
def create_vector_index(pdf_bytes, file_name):
    """
    Process the PDF, generate embeddings, and create
    a FAISS vector index.

    Streamlit caches the result using the PDF bytes
    and filename as function arguments.
    """

    # Load embedding model
    model = load_embedding_model()

    # Extract PDF text
    pages_text = extract_pdf_text(pdf_bytes)

    if not pages_text:
        raise ValueError(
            "No extractable text found in this PDF. "
            "Scanned PDFs require OCR."
        )

    # Generate overlapping chunks
    chunks = split_text_into_chunks(
        pages_text,
        chunk_size=800,
        overlap=100
    )

    if not chunks:
        raise ValueError("No valid text chunks were generated.")

    # Generate embeddings
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # FAISS requires float32 vectors
    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Create cosine-similarity index using inner product
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to FAISS
    index.add(embeddings)

    return index, chunks


# =========================================================
# 6. RETRIEVE RELEVANT DOCUMENT CHUNKS
# =========================================================

def retrieve_relevant_chunks(
    question,
    model,
    index,
    chunks,
    k=4
):
    """
    Convert the question into an embedding
    and retrieve the top 4 relevant PDF chunks.
    """

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    # Retrieve nearest chunks
    number_of_results = min(k, len(chunks))

    scores, indices = index.search(
        question_embedding,
        number_of_results
    )

    retrieved_chunks = []

    for idx in indices[0]:

        if idx != -1:
            retrieved_chunks.append(chunks[idx])

    return retrieved_chunks


# =========================================================
# 7. GROQ LLM RESPONSE GENERATION
# =========================================================

def generate_answer(question, context, chat_history, api_key):
    """
    Generate an answer using Groq.

    The LLM is instructed to answer only from
    the retrieved PDF context.
    """

    client = Groq(api_key=api_key)

    system_prompt = """
    You are a strict PDF Question Answering Assistant.

    Your task is to answer questions using ONLY the
    retrieved context provided from the uploaded PDF.

    STRICT RULES:

    1. Use only the information available in the context.
    2. Never use external knowledge or assumptions.
    3. Never invent facts, explanations, or references.
    4. Include the relevant page citation in your answer
       using the format [Page X].
    5. If information is not available in the context,
       respond exactly:

       I could not find this information in the
       uploaded document.

    6. If multiple pages support the answer, cite all
       relevant page numbers.
    7. Keep answers clear, accurate, and beginner-friendly.
    8. If the context is insufficient to answer a question,
       use the missing-information response above.
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Include recent conversation for follow-up questions
    for message in chat_history[-6:]:

        messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    # Add retrieved document context
    user_prompt = f"""
    RETRIEVED PDF CONTEXT:

    {context}

    USER QUESTION:

    {question}

    Answer the question using only the retrieved context.
    Include page citations wherever applicable.
    """

    messages.append({
        "role": "user",
        "content": user_prompt
    })

    # Call Groq API
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.1,
        max_tokens=1024
    )

    return response.choices[0].message.content


# =========================================================
# 8. SIDEBAR CONFIGURATION
# =========================================================

st.sidebar.title("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload your PDF document",
    type=["pdf"],
    help="Upload a PDF to start asking questions."
)

# Automatically check Streamlit secrets first
try:
    secret_api_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    secret_api_key = ""

# Password input as a fallback
user_api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    placeholder="Enter your Groq API key",
    help="Your API key is used to generate answers."
)

# Prefer securely stored Streamlit secret
api_key = secret_api_key or user_api_key

if secret_api_key:
    st.sidebar.success("Using securely stored API key.")
elif user_api_key:
    st.sidebar.success("API key entered successfully.")
else:
    st.sidebar.warning("Please provide your Groq API key.")

st.sidebar.markdown("---")

st.sidebar.info(
    """
    **How to use:**

    1. Upload a PDF.
    2. Provide your Groq API key.
    3. Wait for document processing.
    4. Ask questions about your PDF.
    5. Expand retrieved chunks to understand
       how RAG finds relevant information.
    """
)


# =========================================================
# 9. CHAT SESSION MANAGEMENT
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_file" not in st.session_state:
    st.session_state.current_file = None

if "rag_data" not in st.session_state:
    st.session_state.rag_data = None


# =========================================================
# 10. PROCESS UPLOADED PDF
# =========================================================

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    # Identify the uploaded document
    current_file = (
        uploaded_file.name,
        pdf_bytes
    )

    # Reset chat when a different PDF is uploaded
    if current_file != st.session_state.current_file:

        st.session_state.current_file = current_file
        st.session_state.messages = []
        st.session_state.rag_data = None

    try:

        # Create or reuse cached vector index
        if st.session_state.rag_data is None:

            index, chunks = create_vector_index(
                pdf_bytes,
                uploaded_file.name
            )

            st.session_state.rag_data = {
                "index": index,
                "chunks": chunks
            }

        st.success(
            f"✅ PDF processed successfully: "
            f"{uploaded_file.name}"
        )

        st.caption(
            f"Total searchable chunks: "
            f"{len(st.session_state.rag_data['chunks'])}"
        )

    except Exception as e:

        st.error(f"PDF processing failed: {str(e)}")
        st.stop()


# =========================================================
# 11. DISPLAY CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display retrieved chunks below each assistant answer
        if message["role"] == "assistant":

            with st.expander("🔍 View Retrieved RAG Chunks"):

                retrieved = message.get(
                    "retrieved_chunks", []
                )

                if retrieved:

                    for i, chunk in enumerate(
                        retrieved, start=1
                    ):

                        st.markdown(
                            f"**Chunk {i}**"
                        )

                        st.code(
                            chunk,
                            language="text"
                        )

                else:
                    st.info("No chunks were retrieved.")


# =========================================================
# 12. CHAT INPUT AND QUESTION ANSWERING
# =========================================================

if uploaded_file is None:

    st.info(
        "👈 Please upload a PDF document from the sidebar "
        "to start chatting."
    )

elif not api_key:

    st.warning(
        "Please enter your Groq API key in the sidebar."
    )

else:

    question = st.chat_input(
        "Ask a question about your uploaded PDF..."
    )

    if question:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:

            # Retrieve cached RAG components
            model = load_embedding_model()

            index = st.session_state.rag_data["index"]
            chunks = st.session_state.rag_data["chunks"]

            # Retrieve top 4 relevant chunks
            retrieved_chunks = retrieve_relevant_chunks(
                question=question,
                model=model,
                index=index,
                chunks=chunks,
                k=4
            )

            # Combine retrieved chunks into context
            context = "\n\n".join(retrieved_chunks)

            with st.chat_message("assistant"):

                with st.spinner("Generating answer..."):

                    answer = generate_answer(
                        question=question,
                        context=context,
                        chat_history=st.session_state.messages[:-1],
                        api_key=api_key
                    )

                st.markdown(answer)

                # Show exact retrieved PDF chunks
                with st.expander(
                    "🔍 View Retrieved RAG Chunks"
                ):

                    for i, chunk in enumerate(
                        retrieved_chunks, start=1
                    ):

                        st.markdown(f"**Chunk {i}**")

                        st.code(
                            chunk,
                            language="text"
                        )

            # Save assistant response and retrieved chunks
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "retrieved_chunks": retrieved_chunks
            })

        except Exception as e:

            st.error(
                f"Something went wrong while generating "
                f"the answer: {str(e)}"
            )
