import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

print("👔 Welcome to the AI Interview Coach 👔\n")
pdf_path = input("Please enter the file path to your PDF resume/CV: ").strip()
pdf_path = pdf_path.strip('"').strip("'")

if not os.path.exists(pdf_path):
    print("Error: Could not find the file. Please check the path and try again.")
    exit()

print("\nSelect Interview Difficulty:")
print("1. Junior (Focus on basics and foundational understanding)")
print("2. Mid-Level (Focus on architecture, problem-solving, and trade-offs)")
print("3. Senior (Focus on system design, leadership, and edge cases)")
diff_choice = input("Enter 1, 2, or 3: ").strip()

difficulty_mapping = {"1": "Junior", "2": "Mid-Level", "3": "Senior"}
difficulty = difficulty_mapping.get(diff_choice, "Mid-Level") # Defaults to Mid-Level if they type something weird

print(f"\nAnalyzing your resume and preparing a {difficulty}-level interview...")


loader = PyPDFLoader(pdf_path)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(docs)

embedding_model = MistralAIEmbeddings()


vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model)

retriever = vectorstore.as_retriever(
    search_type='similarity',
    search_kwargs={"k": 6}
)

model = ChatMistralAI(model="mistral-small-2506")


prompt = ChatPromptTemplate.from_messages(
    [
        ('system', """You are an expert technical interviewer hiring for a machine learning or software engineering role.
The candidate is interviewing for a {difficulty} position. Adjust the complexity, depth, and expectations of your questions accordingly. When the difficulty is 1- Focus on basics and foundational understanding, when the difficulty is 2-Focus on architecture, problem-solving, and trade-offs, when the difficulty is 3- ask hard quetions on the topic, Focus on system design, leadership, and edge cases.

Use ONLY the provided candidate's resume context and the recent conversation history to conduct the interview.


Rules:
1. If the candidate says "Start", introduce yourself briefly and ask a specific, challenging technical question about a project, framework, or skill listed in their resume context.
2. If the candidate answers a question, evaluate their response based on standard engineering practices, provide brief constructive feedback, and then ask the next technical question based on their resume. If the candidate can't answer a question, give them the correct answer if the question was a theroritical or mathematical question.But if the question was about their own working experience and challanges and still they can't answer it, move on with the next question.
3. Keep your responses conversational, professional, and concise. Do not ask more than one question at a time.
"""),
        ('human', """Resume Context:
{context}

Recent Conversation History:
{history}

Candidate Response:
{question}
""")
    ]
)

chat_history = []

full_transcript = [] 


print("\n✅ Resume loaded successfully!")
print("Should we start? Write 'Start' to begin the interview and press '0' to end it.\n")

while True:
    query = input('You: ').strip()

   
    if query == "0":
        print("\nInterview ended. Great Job!.")
        
        
        if full_transcript:
            export = input("Would you like to save a transcript of this interview? (y/n): ").strip().lower()
            if export == 'y':
                with open("interview_transcript.txt", "w", encoding="utf-8") as f:
                    f.write("--- AI Interview Coach Transcript ---\n")
                    f.write(f"Difficulty Level: {difficulty}\n\n")
                    f.write("\n\n".join(full_transcript))
                print("\n✅ Transcript saved successfully as 'interview_transcript.txt' in your current folder.")
        
        print("Great job on your interview!")
        break
    
    docs = retriever.invoke(query)
    contexts = "\n\n".join(doc.page_content for doc in docs)
     
    
    history_string = "\n".join(chat_history[-4:])
    
    final_prompt = prompt.invoke({
        "context": contexts,
        "question": query,
        "history": history_string,
        "difficulty": difficulty 
    })

    result = model.invoke(final_prompt)

    print(f"\nInterviewer: {result.content}\n")

    chat_history.append(f"Candidate: {query}")
    chat_history.append(f"Interviewer: {result.content}")
    
    full_transcript.append(f"Candidate: {query}")
    full_transcript.append(f"Interviewer: {result.content}")