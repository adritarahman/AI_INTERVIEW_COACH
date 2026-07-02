import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Interview Coach", page_icon="👔", layout="centered")
st.title("👔 AI Interview Coach")

# --- SESSION STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "short_history" not in st.session_state:
    st.session_state.short_history = []
if "full_transcript" not in st.session_state:
    st.session_state.full_transcript = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None
if "interview_active" not in st.session_state:
    st.session_state.interview_active = False
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("1. Setup Interview")
    uploaded_file = st.file_uploader("Upload Resume/CV (PDF)", type="pdf", key=f"resume_upload_{st.session_state.uploader_key}")
    
    difficulty = st.selectbox(
        "Select Difficulty",
        ["Junior", "Mid-Level", "Senior"],
        index=1,
        help="Changes the depth and complexity of the questions."
    )
    
    # Process the file only when the user clicks the button
    if uploaded_file and uploaded_file.name != st.session_state.processed_file:
        if st.button("Process Resume & Start"):
            with st.spinner("Analyzing resume..."):
                # Save uploaded file temporarily for PyPDFLoader
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                
                try:
                    loader = PyPDFLoader(tmp_path)
                    docs = loader.load()
                    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
                    chunks = splitter.split_documents(docs)
                    
                    embedding_model = MistralAIEmbeddings()
                    # Ephemeral database in memory
                    vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model)
                    
                    st.session_state.retriever = vectorstore.as_retriever(
                        search_type='similarity', search_kwargs={"k": 6}
                    )
                    st.session_state.processed_file = uploaded_file.name
                    st.session_state.interview_active = True
                    st.session_state.difficulty = difficulty
                    
                    # Reset memory for a fresh interview
                    st.session_state.messages = []
                    st.session_state.short_history = []
                    st.session_state.full_transcript = []
                    
                finally:
                    os.remove(tmp_path)
            st.success("Ready! Type 'Start' in the chat to begin.")

    st.divider()
   
    
    # End button locks the chat and clears the database from memory
    if st.session_state.interview_active:
        st.header("2. End Interview")
        
        if st.button("End Interview & Clear Data"):
            # 1. Turn off the chat
            st.session_state.interview_active = False
            
            # 2. Clear the AI's memory
            st.session_state.retriever = None 
            st.session_state.processed_file = None 
            
            # 3. This clears the actual file uploader widget in the UI
            st.session_state.uploader_key += 1

            st.warning("Interview ended. Great Job!")
            st.rerun()
        
    

    # Transcript Download Button (Only shows if there is a conversation)
    if len(st.session_state.full_transcript) > 0:
        transcript_text = "--- AI Interview Coach Transcript ---\n"
        transcript_text += f"Difficulty Level: {st.session_state.get('difficulty', 'Mid-Level')}\n\n"
        transcript_text += "\n\n".join(st.session_state.full_transcript)
        
        st.download_button(
            label="📥 Download Transcript",
            data=transcript_text,
            file_name="interview_transcript.txt",
            mime="text/plain"
        )

# --- MAIN CHAT INTERFACE ---
if st.session_state.interview_active and st.session_state.retriever:
    
    # Display the beautiful chat UI
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # The Chat Input box
    query = st.chat_input("Type 'Start' to begin, or answer the interviewer's question...")
    
    if query:
        # 1. Display user message immediately
        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})
        
        # 2. Generate and display AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Fetch exact resume context
                docs = st.session_state.retriever.invoke(query)
                contexts = "\n\n".join(doc.page_content for doc in docs)
                
                # Fetch recent history so it remembers the question
                history_string = "\n".join(st.session_state.short_history[-4:])
                
                llm = ChatMistralAI(model="mistral-small-2506")
                prompt = ChatPromptTemplate.from_messages([
                    ('system', """You are an expert technical interviewer hiring for a machine learning or software engineering role.
The candidate is interviewing for a {difficulty} position. Adjust the complexity, depth, and expectations of your questions accordingly.

Use ONLY the provided candidate's resume context and the recent conversation history to conduct the interview.

Rules:
1. If the candidate says "Start", introduce yourself briefly and ask a specific, challenging technical question about a project, framework, or skill listed in their resume context.
2. If the candidate answers a question, evaluate their response based on standard engineering practices, provide brief constructive feedback, and then ask the next technical question based on their resume.
3. Keep your responses conversational, professional, and concise. Do not ask more than one question at a time."""),
                    ('human', """Resume Context:
{context}

Recent Conversation History:
{history}

Candidate Response:
{question}""")
                ])
                
                final_prompt = prompt.invoke({
                    "context": contexts,
                    "question": query,
                    "history": history_string,
                    "difficulty": st.session_state.difficulty
                })
                
                response = llm.invoke(final_prompt)
                st.markdown(response.content)
                
        # 3. Save everything to session state
        st.session_state.messages.append({"role": "assistant", "content": response.content})
        
        user_log = f"Candidate: {query}"
        ai_log = f"Interviewer: {response.content}"
        
        # Append to short-term memory (for the AI prompt)
        st.session_state.short_history.extend([user_log, ai_log])
        # Append to long-term memory (for the transcript export)
        st.session_state.full_transcript.extend([user_log, ai_log])
        
        st.rerun() # Refresh page to update UI smoothly
        
elif not st.session_state.retriever:
    st.info("👈 Upload your resume and click 'Process Resume & Start' in the sidebar to begin.")