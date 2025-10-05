# import google.generativeai as genai
# genai.configure(api_key="YOUR_GEMINI_API_KEY")

# # Convert generator to list to see models
# models = list(genai.list_models())
# print(models)

# from dotenv import load_dotenv
# import os

# load_dotenv()
# print(os.getenv("GEMINI_API_KEY"))  # should print your API key


# new test code

# import google.generativeai as genai
# import os
# from dotenv import load_dotenv

# load_dotenv()
# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# if not GEMINI_API_KEY:
#     raise ValueError("❌ GEMINI_API_KEY not set or invalid")
# genai.configure(api_key=GEMINI_API_KEY)

# models = list(genai.list_models())
# print(models)

# import google.generativeai as genai

# genai.configure(api_key="AIzaSyAX9Ni8hj84V0OOwhsf7buKYLTTLcuShYc")
# #genai.api_key = "AIzaSyAX9Ni8hj84V0OOwhsf7buKYLTTLcuShYc"

# # Select the Gemini model
# model = genai.get_model("models/gemini-2.5-pro")  # or any free/latest model

# response = model.generate(
#     prompt="Hello, generate a response for me.",
#     temperature=0.7,
#     max_output_tokens=500
# )

# print(response.output_text)

import google.generativeai as genai

# 1️⃣ Configure API key
genai.configure(api_key="AIzaSyAX9Ni8hj84V0OOwhsf7buKYLTTLcuShYc")

# 2️⃣ Choose a free Gemini model
model_name = "models/gemini-2.5-flash-lite"  # Free/latest stable text model

# 3️⃣ Generate answer
response = genai.chat(
    model=model_name,
    messages=[
        {"role": "system", "content": "Answer only using the following resources. If answer not found, say 'question out of scope'."},
        {"role": "user", "content": "YOUR_QUESTION_HERE"}
    ]
)

print(response.last)  # The text reply

