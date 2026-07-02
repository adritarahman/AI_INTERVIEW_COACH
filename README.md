# AI_INTERVIEW_COACH  
A Retrieval-Augmented Generation (RAG) application built with Streamlit and LangChain that simulates a live, technical interview based entirely on your uploaded resume or CV.   

This project is a follow-up to my previous StudyMate application, pivoting the underlying RAG architecture from exploratory document summarization to structured, conversational evaluation.  

## What It Does  

### Resume-Driven Questioning:     
Parses uploaded PDF resumes using PyPDFLoader and embeds the text using MistralAIEmbeddings. The AI dynamically targets specific projects, technical stacks, and skills listed on your CV.   

### Granular Context Retrieval:   
Utilizes a highly focused, short chunking strategy (chunk_size=300, chunk_overlap=50) and strict Similarity Search through an in-memory Chroma DB instance to pull the exact context needed for single bullet points without extra noise.  

### Adaptive Difficulty Levels:   
Features a sidebar difficulty selector (Junior, Mid-Level, Senior) that dynamically updates the system prompt to adjust question depth, expectations, and architectural complexity.   

### Conversational Context Memory:   
Maps a rolling short-term chat memory string back into the prompt loop, enabling the AI to keep track of questions asked and accurately evaluate user responses.   

### Privacy-First (Ephemeral Memory):   
To keep data secure, the Chroma vector database runs entirely in volatile RAM. Clicking the "End Interview" button triggers a custom dynamic key reset in Streamlit, completely wiping the session state, the database, and the uploaded file cache.    

### Transcript Exporting:   
Tracks the full conversation independently of the AI's window and generates a clean .txt download button for comprehensive post-interview review.   


## Local Setup  
1. Clone the Repository   
   
git clone https://github.com/Adrita03/interview-coach.git   
cd interview-coach  

3. Set Up a Virtual Environment & Install Dependencies   

python -m venv .venv   
On Windows use: .venv\Scripts\activate    
pip install -r requirements.txt   

5. Configure Environment Variables   
Create a .env file in the root directory and add your Mistral API key:  

Code snippet  
MISTRAL_API_KEY=your_api_key_here  

4. Run the App  
streamlit run UI.py  
