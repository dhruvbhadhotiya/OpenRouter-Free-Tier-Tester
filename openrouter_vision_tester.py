#!/usr/env/bin python3
"""
openrouter_vision_tester.py

A simple utility script to test vision models on OpenRouter.
It automatically looks for free vision models and attempts to ask them to describe a sample image.

Usage:
    export OPENROUTER_API_KEY="sk-or-v1-xxx"
    python openrouter_vision_tester.py
"""

import os
import sys
import base64
import json
import urllib.request
import traceback
from io import BytesIO

try:
    from openai import OpenAI
    import requests
    from dotenv import load_dotenv
    
    load_dotenv()
except ImportError:
    print("Please install requirements: pip install openai requests python-dotenv")
    sys.exit(1)

# Default test models (can be expanded)
# Based on current known free models that support vision on OpenRouter
VISION_MODELS = [
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "google/gemma-3-12b-it:free",
    "qwen/qwen3-vl-30b-a3b-thinking"
]

def fetch_sample_image_base64() -> str:
    """Fetches a sample image from placing it in a base64 string."""
    print("[INFO] Fetching a sample image (a cat placeholder)...")
    url = "https://cataas.com/cat?width=300"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        b64_img = base64.b64encode(response.content).decode('utf-8')
        return f"data:image/jpeg;base64,{b64_img}"
    except Exception as e:
        print(f"[ERROR] Failed to fetch sample image: {e}")
        sys.exit(1)

def discover_free_vision_models():
    print("[INFO] Querying OpenRouter for free vision models...")
    url = "https://openrouter.ai/api/v1/models"
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            free_vision_models = []
            for model in data.get("data", []):
                pricing = model.get("pricing", {})
                prompt = float(pricing.get("prompt", 1))
                completion = float(pricing.get("completion", 1))
                
                # Check if it is a free model
                if prompt == 0.0 and completion == 0.0:
                    arch = model.get("architecture", {})
                    modality = arch.get("modality", "").lower()
                    model_id = model.get("id", "").lower()
                    
                    if "image" in modality or "multimodal" in modality or "vision" in model_id or "vl" in model_id:
                        free_vision_models.append(model["id"])
            return free_vision_models
    except Exception as e:
        print(f"[WARNING] Could not auto-discover free vision models: {e}")
        return []

def main():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("🚨 Error: OPENROUTER_API_KEY environment variable is not set.")
        print("Example: export OPENROUTER_API_KEY='your_api_key_here'")
        sys.exit(1)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )

    print("\n--- OpenRouter Free Vision Model Tester ---\n")
    
    # 1. Discover Models
    discovered_models = discover_free_vision_models()
    models_to_test = list(set(VISION_MODELS + discovered_models))
    print(f"[INFO] Models to test: {models_to_test}\n")

    # 2. Get Image
    image_url_or_b64 = fetch_sample_image_base64()

    # 3. Test Models
    for model in models_to_test:
        print(f"\n======================================")
        print(f"Testing Model: {model}")
        print(f"======================================")
        
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Describe this image in 2 sentences."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": image_url_or_b64
                                }
                            }
                        ]
                    }
                ],
                max_tokens=200
            )
            
            reply = response.choices[0].message.content
            
            actual_model = getattr(response, "model", None) or model
            print(f"[SUCCESS] Responded as: {actual_model}")
            print(f"-> {reply.strip()}")
            
        except Exception as e:
            err_str = str(e)
            if "402" in err_str or "Credits" in err_str:
                print("[ERROR] Model requires credits (Not fully free).")
            elif "429" in err_str or "rate limit" in err_str.lower():
                print("[ERROR] Rate limited (429). You may have hit your Free Tier limit.")
            elif "400" in err_str and "image" in err_str.lower():
                print("[ERROR] Model does not appear to support Vision inputs via this API structure.")
            else:
                print(f"[ERROR] Failed to query model: {e}")
                
    print("\n--- Testing Complete ---")
    
if __name__ == "__main__":
    main()
