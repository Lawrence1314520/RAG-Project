# RAG SYSTEM

## *INTRODUCTION*

>This is a project that shows a simplified version of RAG system

### FUNCTIONALITY 

1. User upload documents (**DOCX, PDF, or TXT**) thorugh the website interface               
2. User ask questions, and the system generates the answer based on the uploaded documents

### PROCESSING

- The system prase the uploaded documents using the python libraries and spilts the extracted text into multiple chunks
- Each chunk is sent to the Gemini embedding model through the API, which converts the text into vector embeddings
- The vectors, together with the corresponding text chunks, are stored in a **local Python dictionary**
- When user submits a question, PC gets the vector of the question from the same embedding model, comparing the question vector with the stored document vectors using ***cosine similarity*** and retrieving the most relevant text chunks
- These retrieved chunks are combined with the user's question to construct the final prompt which is sent to Gemini generative model
- Generative model sends back the answer based on the question and reference chunks