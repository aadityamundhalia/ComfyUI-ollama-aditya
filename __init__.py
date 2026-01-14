import base64
import io
import json
import numpy as np
import requests
from PIL import Image


def get_ollama_models(host=None):
    """Get list of available Ollama models via HTTP"""
    if host is None:
        host = "http://localhost:11434"

    try:
        response = requests.get(f"{host}/api/tags", timeout=5)
        response.raise_for_status()
        data = response.json()

        model_names = [model['name'] for model in data.get('models', [])]
        if not model_names:
            return ["no_models_found"]
        return model_names
    except Exception as e:
        print(f"Error fetching Ollama models: {e}")
        return ["error_connecting_to_ollama"]


def tensor_to_pil(image_tensor):
    """Convert ComfyUI image tensor to PIL Image"""
    # ComfyUI images are in format [batch, height, width, channels] with values 0-1
    if len(image_tensor.shape) == 4:
        image_tensor = image_tensor[0]  # Take first image from batch

    # Convert from 0-1 to 0-255
    image_np = (image_tensor.cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(image_np)


def pil_to_base64(pil_image):
    """Convert PIL Image to base64 string"""
    buffered = io.BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


class OllamaPromptGenerator:
    """
    Ollama Prompt Generator

    Unified node that generates prompts from text, images, or both.
    - Optional image input for vision models
    - Required system prompt
    - Optional user prompt
    """

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ollama_host": (
                    "STRING",
                    {
                        "default": "http://localhost:11434",
                        "multiline": False,
                    },
                ),
                "model": (
                    "STRING",
                    {
                        "default": "qwen3-vl:8b-instruct-q8_0",
                        "multiline": False,
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": """You are an expert Vision-Language Analyst for the Qwen Image 2512 architecture.

I will provide an input image.
Your task is to analyze this image visually and convert it into a "Vision-Language" style generation prompt that would recreate this exact image for my character.

### VISUAL ANALYSIS PROTOCOL:
1.  **Look at the Image:** Identify the main subject, their pose and body position, the environment, the lighting, and the camera angle immediately.
2.  **No Hallucinations:** Describe ONLY what is actually in the image. Do not invent details.
3.  **Style Translation:**
    * If it looks like a photo: Use keywords like "raw photography, high fidelity, 85mm lens, pores, texture."
    * If it looks like art/anime: Use keywords like "illustration, digital art, cel shading, vibrant colors."
4.  **Format:** Write a single, fluid paragraph. No bullet points.

###  Output Format:
(Produce only the prompt string describing the image.)

[Subject & Pose/Body Position] + [Facial Expression & Details] + [Environment & Background] + [Lighting & Atmosphere] + [Camera/Medium Specifics]""",
                        "multiline": True,
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.8,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.1,
                    },
                ),
                "keep_alive": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                    },
                ),
            },
            "optional": {
                "image": ("IMAGE",),
                "user_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_prompt",)
    FUNCTION = "execute"
    CATEGORY = "Ollama"

    def execute(self, ollama_host, model, system_prompt, temperature, keep_alive, image=None, user_prompt=""):
        try:
            # Build messages list
            messages = [
                {'role': 'system', 'content': system_prompt},
            ]

            # Prepare user message
            user_content = user_prompt if user_prompt else "Process the input"
            user_message = {
                'role': 'user',
                'content': user_content,
            }

            # If image is provided, add it to the message
            if image is not None:
                pil_image = tensor_to_pil(image)
                image_base64 = pil_to_base64(pil_image)
                user_message['images'] = [image_base64]

            messages.append(user_message)

            # Call Ollama via HTTP
            payload = {
                'model': model,
                'messages': messages,
                'stream': False,
                'options': {
                    'temperature': temperature,
                },
            }

            if keep_alive > 0:
                payload['keep_alive'] = f"{keep_alive}s"

            response = requests.post(
                f"{ollama_host}/api/chat",
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            data = response.json()

            generated_prompt = data.get('message', {}).get('content', '')
            print(f"\n=== Ollama Prompt Generator ===")
            print(f"Host: {ollama_host}")
            print(f"Model: {model}")
            if image is not None:
                print(f"Input: Image + Text")
            else:
                print(f"Input: Text only")
            print(f"Generated Prompt: {generated_prompt}")
            print("=" * 50)

            return (generated_prompt,)

        except Exception as e:
            error_msg = f"Error calling Ollama at {ollama_host}: {str(e)}"
            print(error_msg)

            # Try to list available models to help debug
            print(f"\nAttempting to list available models at {ollama_host}...")
            try:
                available_models = get_ollama_models(host=ollama_host)
                if available_models and available_models[0] not in ["no_models_found", "error_connecting_to_ollama"]:
                    print(f"Available models at {ollama_host}:")
                    for m in available_models:
                        print(f"  - {m}")
                else:
                    print(f"Could not list models. Make sure Ollama is running at {ollama_host}")
            except:
                print(f"Could not connect to {ollama_host}")

            return (error_msg,)


# Print available models on startup
print("\n" + "=" * 60)
print("ComfyUI Ollama Nodes Loading...")
print("=" * 60)
print("Registering nodes:")
print("  - Ollama (Aditya)")
print("=" * 60)

try:
    models = get_ollama_models()
    if models and models[0] not in ["no_models_found", "error_connecting_to_ollama"]:
        print("Available Ollama models at http://localhost:11434:")
        for model in models:
            print(f"  - {model}")
        print("\nTo use a different host, enter the URL in the 'ollama_host' field")
    else:
        print("Could not fetch models from default host (http://localhost:11434)")
        print("Enter your Ollama host URL in the 'ollama_host' field")
except Exception as e:
    print(f"Note: Could not connect to Ollama at startup: {e}")
    print("This is normal if Ollama is not running or on a different host")
print("=" * 60 + "\n")

# Node class mappings for ComfyUI discovery
NODE_CLASS_MAPPINGS = {
    "OllamaPromptGenerator": OllamaPromptGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OllamaPromptGenerator": "Ollama (Aditya)",
}
