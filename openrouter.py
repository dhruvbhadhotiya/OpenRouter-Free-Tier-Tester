import os
from openai import OpenAI
import traceback
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not API_KEY:
    print("🚨 Error: OPENROUTER_API_KEY environment variable is not set.")
    print("Please set it before running this script.")
    print("Example: export OPENROUTER_API_KEY='your_api_key_here'")
    exit(1)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

print("🤖 OpenRouter Streaming Chat Started")
print("Type 'exit' to quit\n")

messages = []

while True:

    try:
        user_input = input("You: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Session ended.")
            break

        messages.append({
            "role": "user",
            "content": user_input
        })

        print("\n--- DEBUG INFO ---")
        print("Model being sent:", "openrouter/free")
        print("Message count:", len(messages))
        print("Sending request...")
        print("------------------\n")

        stream = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
            stream=True,
            extra_headers={
                "HTTP-Referer": "http://localhost",
                "X-OpenRouter-Title": "OpenRouter CLI Chat"
            }
        )

        print("AI: ", end="", flush=True)

        assistant_reply = ""
        actual_model = None

        for chunk in stream:

            # Save actual model used
            if hasattr(chunk, "model") and chunk.model:
                actual_model = chunk.model

            # Sometimes choices is empty
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            if delta and delta.content:
                token = delta.content
                print(token, end="", flush=True)
                assistant_reply += token

        print("\n")

        messages.append({
            "role": "assistant",
            "content": assistant_reply
        })

        print("--- DEBUG RESPONSE ---")
        print("Actual Model Used:", actual_model)
        print("Reply length:", len(assistant_reply))
        print("----------------------\n")

    except Exception as e:

        print("\n🚨 ERROR OCCURRED")
        print(str(e))

        print("\nFull traceback:")
        traceback.print_exc()
        print("\n")