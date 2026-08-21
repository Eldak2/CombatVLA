import base64
import requests
import json
import os
from PIL import Image

# Настройки Ollama
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "llava:7b"  # или llava:7b, если qwen не работает

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def get_response_from_ollama(image_b64_list, prompt="Describe what you see on the screen and suggest an action."):
    messages = [
        {
            "role": "user",
            "content": prompt,
            "images": image_b64_list
        }
    ]
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("message", {}).get("content", "")
        else:
            return f"Ошибка: {resp.status_code} - {resp.text}"
    except Exception as e:
        return f"Ошибка соединения: {e}"

if __name__ == "__main__":
    image_dir = "./test_images"
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
        Image.new('RGB', (100,100), color='red').save(os.path.join(image_dir, "00001.png"))

    image_path = os.path.join(image_dir, "00001.png")
    if os.path.exists(image_path):
        b64 = encode_image_to_base64(image_path)
        response = get_response_from_ollama([b64], "Describe what you see on the screen and suggest an action.")
        print("Ответ CombatVLA:", response)
    else:
        print("Нет изображения")