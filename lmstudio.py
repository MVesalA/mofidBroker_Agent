
from openai import OpenAI
import sys
from pathlib import Path

PROJECT_DIR = Path.home() / "Projects" / "Mofid_AI"
sys.path.insert(0, str(PROJECT_DIR))

# from config.settings import (
#     BASE_URL,
#     API_KEY,
#     MODEL_NAME,
#     REQUEST_TIMEOUT
# )
BASE_URL = "http://10.231.155.12:5000/v1"

API_KEY = "openai/gpt-oss-20b"

MODEL_NAME = "openai/gpt-oss-20b"

TEMPERATURE = 0.2

MAX_TOOL_CALLS = 8

REQUEST_TIMEOUT = 120

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    timeout=REQUEST_TIMEOUT
)


def get_available_models():

    models = client.models.list()

    return [model.id for model in models.data]


def chat(
    messages,
    temperature=0.2,
    tools=None,
    tool_choice="auto"
):

    kwargs = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature
    }

    if tools is not None:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice

    return client.chat.completions.create(**kwargs)
