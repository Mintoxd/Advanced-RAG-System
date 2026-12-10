import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

model = os.getenv("GEMINI_MODEL")

print("Testing Gemini Generation...")

response = client.models.generate_content(
    model=model,
    contents="Explain Retrieval Augmented Generation in two sentences."
)

print("\nGeneration Successful!")
print(response.text)