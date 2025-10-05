from flask import Flask, request, jsonify
import json
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import faiss

# ----------------- CONFIG -----------------
#FAISS_INDEX_PATH = "faiss_index"
FAISS_INDEX_PATH = os.path.abspath("external_faiss_index")
KNOWLEDGE_JSON = "knowledge_base.json"
EXTERNAL_LOG = "external_texts.json"
HUGGINGFACE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # example model
# -----------------------------------------

app = Flask(__name__)

# ----------------- INITIALIZE -----------------
embeddings = HuggingFaceEmbeddings(model_name=HUGGINGFACE_MODEL)

# Load FAISS index
if os.path.exists(FAISS_INDEX_PATH):
    faiss_index = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
else:
    faiss_index = None
    print("FAISS index not found. Please create it first.")

# Load knowledge base
if os.path.exists(KNOWLEDGE_JSON):
    with open(KNOWLEDGE_JSON, "r", encoding="utf-8") as f:
        knowledge_data = json.load(f)
else:
    knowledge_data = []

# Ensure external log exists
if not os.path.exists(EXTERNAL_LOG):
    with open(EXTERNAL_LOG, "w", encoding="utf-8") as f:
        json.dump([], f)


# ----------------- FAISS SEARCH -----------------
def search_faiss(query, k=3):
    if not query or query.strip() == "":
        return []
    if not faiss_index:
        return []
    results = faiss_index.similarity_search(query, k=k)
    return [doc.page_content for doc in results]

# ----------------- LOGGING -----------------
def log_external_qa(question, answer):
    with open(EXTERNAL_LOG, "r+", encoding="utf-8") as f:
        data = json.load(f)
        data.append({"question": question, "answer": answer})
        f.seek(0)
        json.dump(data, f, indent=2)
        f.truncate()


# ----------------- GEMINI FALLBACK -----------------
import google.generativeai as genai

# Configure your API key
GEN_API_KEY = os.getenv("GOOGLE_API_KEY")  # or set manually
if not GEN_API_KEY:
    GEN_API_KEY = "AIzaSyAX9Ni8hj84V0OOwhsf7buKYLTTLcuShYc"
genai.configure(api_key=GEN_API_KEY)

# Example: using the free Gemini model
GEMINI_MODEL = "models/gemini-2.5-t"  # free/latest model

def ask_gemini(question, context_docs):
    """
    Ask Gemini API with context. If answer not found in context, return out-of-scope.
    """
    context_text = "\n\n".join(context_docs) if context_docs else ""
    prompt = (
        f"Answer only using the following documents/websites/GitHub repo if relevant:\n"
        f"{context_text}\n\n"
        f"Question: {question}\nAnswer:"
    )
    try:
        response = genai.generate_text(
            model=GEMINI_MODEL,
            prompt=prompt,
            temperature=0
        )
        answer = response.text.strip()
        if not answer:
            return "question out of scope"
        return answer
    except Exception as e:
        print("Gemini API error:", e)
        return "question out of scope"


# ----------------- FLASK ENDPOINT -----------------
@app.route("/ask", methods=["POST"])
# def ask():
#     data = request.json
#     if not data or "query" not in data:
#         return jsonify({"error": "No query provided"}), 400

#     user_query = data.get("query")
#     if not user_query or user_query.strip() == "":
#         return jsonify({"error": "Empty query"}), 400

#     # Step 1: Search FAISS knowledge base
#     context_docs = search_faiss(user_query)

#     if context_docs:
#         answer = "\n\n".join(context_docs)
#     else:
#         # Step 2: Ask Gemini API
#         answer = ask_gemini(user_query, context_docs)

#         # Step 3: Log new Q&A
#         log_external_qa(user_query, answer)

#     return jsonify({"answer": answer})

def ask():
    data = request.json
    if not data or "query" not in data:
        return jsonify({"error": "No query provided"}), 400

    user_query = data.get("query")
    if not user_query or user_query.strip() == "":
        return jsonify({"error": "Empty query"}), 400

    # Step 1: Search FAISS knowledge base
    context_docs = search_faiss(user_query)

    if context_docs:
        # If found in FAISS → return those results
        answer = "\n\n".join(context_docs)
    else:
        # Step 2: Ask Gemini API with strict context
        try:
            model = genai.GenerativeModel(
                GEMINI_MODEL,
                system_instruction=(
                    "You are an expert Q&A system focused on NASA Biological and Physical Sciences. "
                    "Answer ONLY from the following sources: "
                    "https://science.nasa.gov/biological-physical/data/, "
                    "https://public.ksc.nasa.com/nslsl/, "
                    "https://taskbook.nasaprs.com/tbp/welcome.cfm, "
                    "https://github.com/jgalazka/SB_publications. "
                    "If the question is unrelated, reply exactly with: 'question out of scope'."
                )
            )

            response = model.generate_content(user_query)
            answer = response.text.strip()

            # Step 3: Handle out-of-scope
            if not answer or answer.strip().lower() == "question out of scope":
                answer = "question out of scope"
            else:
                # Step 4: Log new Q&A
                log_external_qa(user_query, answer)

        except Exception as e:
            answer = f"🚨 Gemini API error: {e}"

    return jsonify({"answer": answer})


# def ask():
#     data = request.json
#     if not data or "query" not in data:
#         return jsonify({"error": "No query provided"}), 400

#     user_query = data.get("query")
#     if not user_query or user_query.strip() == "":
#         return jsonify({"error": "Empty query"}), 400

#     # Step 1: Search FAISS knowledge base
#     context_docs = search_faiss(user_query)

#     if context_docs:
#         # If found in FAISS → return those results
#         answer = "\n\n".join(context_docs)
#     else:
#         # Step 2: Ask Gemini API with your 4 resources
#         answer = ask_gemini(user_query, context_docs)

#         # Step 3: If Gemini fails, mark as out of scope
#         if not answer or answer.strip() == "":
#             answer = "question out of scope"

#         # Step 4: Log new Q&A
#         log_external_qa(user_query, answer)

#     return jsonify({"answer": answer})

# ----------------- RUN -----------------
if __name__ == "__main__":
    app.run(debug=True)