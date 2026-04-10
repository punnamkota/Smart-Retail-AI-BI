import os
from google import genai
# Using the key you provided in app.py
client = genai.Client(api_key="AIzaSyAFyEMrh-qk1a34aGt-HPmg4v-LKugqnRU")
try:
    print("Fetching available models for your API key...")
    for m in client.models.list():
        # Clean the name to what we should use in the code
        clean_name = m.name.replace("models/", "")
        print(f"AVAILABLE: {clean_name}")
except Exception as e:
    print(f"Error: {e}")
