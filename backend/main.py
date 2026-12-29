
import os
import re
import threading
from pathlib import Path

import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import BigramLanguageModel, block_size


# ----------------------------------
# Configuration
# ----------------------------------

DEVICE = "cpu"

torch.set_num_threads(1)

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "checkpoint.pt"

generation_lock = threading.Lock()


# ----------------------------------
# FastAPI application
# ----------------------------------

app = FastAPI(
    title="Vaani GPT",
    description="Character-level transformer language model",
    version="0.1.0"
)


# ----------------------------------
# CORS configuration
# ----------------------------------

origins = [
    "https://vaani-gpt.vercel.app",
    "https://vaani-gpt-frontend.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------
# Load trained checkpoint
# ----------------------------------

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

chars = checkpoint["chars"]
vocab_size = len(chars)

stoi = {
    ch: i for i, ch in enumerate(chars)
}

itos = {
    i: ch for i, ch in enumerate(chars)
}


def encode(text):
    return [stoi[c] for c in text]


def decode(tokens):
    return "".join(itos[i] for i in tokens)


# ----------------------------------
# Initialize model
# ----------------------------------

model = BigramLanguageModel(vocab_size)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

parameter_count = sum(
    p.numel() for p in model.parameters()
)

print("Vaani GPT loaded successfully")
print(f"Vocabulary size: {vocab_size}")
print(f"Parameters: {parameter_count:,}")
print(f"Device: {DEVICE}")


# ----------------------------------
# Request schema
# ----------------------------------

class GenerateRequest(BaseModel):

    prompt: str = Field(
        min_length=1,
        max_length=1000
    )

    max_new_tokens: int = Field(
        default=400,
        ge=1,
        le=2000
    )

    temperature: float = Field(
        default=0.7,
        ge=0.1,
        le=2.0
    )


# ----------------------------------
# Parse generated literary reflection
# ----------------------------------

def parse_reflection(text):

    text = re.split(
        r"\[(?:END|SITUATION)\]",
        text,
        maxsplit=1
    )[0].strip()

    if not text.startswith("[THEME]"):
        text = "[THEME]\n" + text

    fields = {
        "theme": None,
        "author": None,
        "sahitya": None,
        "meaning": None
    }

    pattern = (
        r"\[(THEME|AUTHOR|SAHITYA|MEANING)\]"
        r"\s*(.*?)(?=\[[A-Z_]+\]|$)"
    )

    matches = re.findall(
        pattern,
        text,
        flags=re.DOTALL
    )

    expected_order = [
        "theme",
        "author",
        "sahitya",
        "meaning"
    ]

    last_index = -1

    for key, value in matches:

        key = key.lower()
        value = value.strip()

        if not value:
            continue

        current_index = expected_order.index(key)

        # Stop at repeated or out-of-order fields.
        if current_index <= last_index:
            break

        fields[key] = value
        last_index = current_index

    return fields


# ----------------------------------
# API endpoints
# ----------------------------------

@app.get("/")
def root():
    return {
        "name": "Vaani GPT",
        "version": "0.1.0",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ready": True,
        "vocab_size": vocab_size,
        "parameters": parameter_count,
        "context_length": block_size,
        "device": DEVICE
    }


@app.post("/generate")
def generate(request: GenerateRequest):

    prompt = request.prompt

    if not prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Prompt cannot be empty."
        )

    # Validate characters against training vocabulary
    unsupported = sorted(
        set(prompt) - set(chars)
    )

    if unsupported:
        raise HTTPException(
            status_code=422,
            detail=(
                "Unsupported characters: "
                + ", ".join(repr(c) for c in unsupported)
            )
        )

    try:

        context = torch.tensor(
            [encode(prompt)],
            dtype=torch.long,
            device=DEVICE
        )

        input_length = context.shape[1]

        # Generate using the trained model
        with generation_lock, torch.inference_mode():
            output = model.generate(
                context,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature
            )

        # Remove original prompt from generated output
        generated_tokens = output[
            0, input_length:
        ].tolist()

        generated_text = decode(generated_tokens)

        # Extract structured literary fields
        reflection = parse_reflection(generated_text)

        # Remove subsequent generated records
        cleaned_text = generated_text.split("[END]", 1)[0]
        cleaned_text = cleaned_text.split("[SITUATION]", 1)[0]
        cleaned_text = cleaned_text.strip()

        # Return actual model output and structured reflection
        return {
             "prompt": prompt,
             "generated_text": cleaned_text,
             "reflection": reflection,
             "generated_tokens": len(generated_tokens),
             "complete": all(
              reflection.get(key)
              for key in ("theme", "author", "sahitya")
             ) and "[END]" in generated_text,

            "finish_reason": (
            "stop"
            if "[END]" in generated_text
            else "next_record"
            if "[SITUATION]" in generated_text
            else "length"
    ),

    "model": "vaani-v0.1"
        }

    except Exception as e:

        print(f"Generation error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Model generation failed."
        )
