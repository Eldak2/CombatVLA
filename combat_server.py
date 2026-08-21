import base64
import io
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image
import requests
import os

app = FastAPI(title="CombatVLA Local Server")

# Настройки Ollama
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "llava:7b"  # или qwen2.5-vl:7b, если скачаешь

class ImageRequest(BaseModel):
    image: str  # base64 без заголовка
    prompt: str = "What should I do next in this game? Give concise action."

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def get_response_from_ollama(image_b64_list, prompt):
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
            return f"ERROR: {resp.status_code} - {resp.text}"
    except Exception as e:
        return f"ERROR: {e}"

@app.post("/predict")
async def predict(request: ImageRequest):
    try:
        # Преобразуем base64 в изображение
        img_data = base64.b64decode(request.image)
        img = Image.open(io.BytesIO(img_data))
        # Сохраняем в временный файл (для простоты)
        temp_path = "temp_screenshot.png"
        img.save(temp_path, format="PNG")
        
        # Кодируем в base64 для отправки в Ollama
        b64 = encode_image_to_base64(temp_path)
        response = get_response_from_ollama([b64], request.prompt)
        
        # Удаляем временный файл
        os.remove(temp_path)
        
        return {"action": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)