"""Main module for Fragaria - Chain of Thought Reasoning API"""

import os
import asyncio
import random
import json
import time
from typing import List, Dict, Optional, Any
import ipaddress
import secrets
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.openapi.utils import get_openapi
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import yaml

from .core import FragariaCore

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), "config.yaml")

try:
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)
    
    # Initialize Fragaria core
    fragaria_core = FragariaCore(config_path)
except ValueError as e:
    print(f"Configuration Error: {e}")
    print("Please update your config.yaml file with valid API keys.")
    fragaria_core = None
except FileNotFoundError:
    print(f"Configuration file not found at {config_path}")
    print("Please create a config.yaml file with your API keys.")
    fragaria_core = None
except Exception as e:
    print(f"Error initializing Fragaria core: {e}")
    fragaria_core = None

# FastAPI setup
app = FastAPI(
    title="Chain of Thought Reasoning API",
    description="An API for performing chain of thought reasoning using various LLM providers.",
    version="1.0.0",
)

def _server_config() -> Dict[str, Any]:
    try:
        return (config or {}).get("server", {}) or {}
    except NameError:
        return {}


def get_api_token() -> Optional[str]:
    """API token from FRAGARIA_API_TOKEN or server.api_token in config.yaml."""
    token = os.environ.get("FRAGARIA_API_TOKEN") or _server_config().get("api_token")
    return str(token) if token else None


def get_cors_origins() -> List[str]:
    """Allowed browser origins from FRAGARIA_CORS_ORIGINS (comma-separated) or
    server.cors_origins in config.yaml. Wildcards are ignored."""
    raw = os.environ.get("FRAGARIA_CORS_ORIGINS")
    if raw is not None:
        origins = raw.split(",")
    else:
        origins = _server_config().get("cors_origins") or []
    cleaned = [str(o).strip() for o in origins if str(o).strip()]
    if "*" in cleaned:
        print("Warning: '*' in CORS origins is ignored; list the allowed origins explicitly.")
    return [o for o in cleaned if o != "*"]


def is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


_bearer = HTTPBearer(auto_error=False)


def require_api_token(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> None:
    """Check the bearer token when an API token is configured."""
    token = get_api_token()
    if not token:
        return
    provided = credentials.credentials if credentials else ""
    if not secrets.compare_digest(provided.encode(), token.encode()):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API token",
            headers={"WWW-Authenticate": "Bearer"},
        )


# CORS: only explicitly listed origins, no credentials (the API uses bearer tokens)
_cors_origins = get_cors_origins()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, str]]
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stop: Optional[List[str]] = None
    max_tokens: Optional[int] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    user: Optional[str] = None

class ChatCompletionResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]

@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["chat"],
    dependencies=[Depends(require_api_token)],
)
async def chat_completions(request: ChatCompletionRequest, background_tasks: BackgroundTasks):
    """
    Perform a chat completion using the Chain of Thought reasoning process.
    """
    if fragaria_core is None:
        raise HTTPException(status_code=500, detail="Fragaria core not initialized. Please check your configuration.")
    
    if request.model not in ["faragia-dev"]:
        raise HTTPException(status_code=400, detail="Unsupported model")
    
    system_prompt = next((msg['content'] for msg in request.messages if msg['role'] == 'system'), "")
    
    # Extract user messages and assistant replies in order
    conversation = []
    for msg in request.messages:
        if msg['role'] in ['user', 'assistant']:
            conversation.append(f"{msg['role'].capitalize()}: {msg['content']}")
    
    # Join the conversation history
    conversation_history = "\n".join(conversation)
    
    # Append the conversation history to the system prompt
    full_system_prompt = f"{system_prompt}\n\nConversation history:\n{conversation_history}"
    
    # Get the latest user message
    latest_user_message = next((msg['content'] for msg in reversed(request.messages) if msg['role'] == 'user'), "")
    
    result = await fragaria_core.parallel_cot_reasoning(latest_user_message, full_system_prompt)
    
    response = ChatCompletionResponse(
        id=f"chatcmpl-{random.randint(1000000, 9999999)}",
        object="chat.completion",
        created=int(time.time()),
        model=request.model,
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(result, indent=2)
                },
                "finish_reason": "stop"
            }
        ],
        usage={
            "prompt_tokens": len(conversation_history.split()) + len(latest_user_message.split()),
            "completion_tokens": len(json.dumps(result).split()),
            "total_tokens": len(conversation_history.split()) + len(latest_user_message.split()) + len(json.dumps(result).split())
        }
    )
    
    background_tasks.add_task(log_interaction, latest_user_message, result, conversation_history)
    
    return response

async def log_interaction(text: str, result: Dict[str, any], conversation_history: str):
    # Implement logging logic here (e.g., to a database or file)
    # Now includes the conversation_history in the log
    pass

# Custom OpenAPI schema
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title="Chain of Thought Reasoning API",
        version="1.0.0",
        description="An API for performing chain of thought reasoning using various LLM providers.",
        routes=app.routes,
    )
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# Mount static files for frontend
frontend_path = os.path.join(os.path.dirname(__file__), "frontend", "public")
build_path = os.path.join(frontend_path, "build")
if os.path.exists(build_path):
    app.mount("/build", StaticFiles(directory=build_path), name="static")

@app.get("/")
async def read_index():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend not available"}

def run_server(host: str = None, port: int = None):
    """Run the Fragaria API server"""
    import uvicorn
    
    # Use config values if not provided
    if host is None:
        host = os.environ.get("FRAGARIA_HOST") or _server_config().get("host", "127.0.0.1")
    if port is None:
        port = _server_config().get("port", 8000)

    check_bind_allowed(host)
    uvicorn.run(app, host=host, port=port)


def check_bind_allowed(host: str) -> None:
    """Refuse to listen beyond loopback without an API token, unless
    FRAGARIA_INSECURE_NO_AUTH=1 is set."""
    if is_loopback_host(host) or get_api_token():
        return
    if os.environ.get("FRAGARIA_INSECURE_NO_AUTH") == "1":
        print(f"Warning: listening on {host} without an API token (FRAGARIA_INSECURE_NO_AUTH=1).")
        return
    raise SystemExit(
        f"Refusing to listen on {host} without an API token. Set FRAGARIA_API_TOKEN "
        "(or server.api_token in config.yaml), bind to 127.0.0.1, or set "
        "FRAGARIA_INSECURE_NO_AUTH=1 to override."
    )

if __name__ == "__main__":
    run_server()