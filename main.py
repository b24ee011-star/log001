import gc
import os
import urllib.request
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from safetensors.torch import load_file
from supabase import Client, create_client

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
MODEL_URL = os.environ.get("MODEL_URL")
MODEL_PATH = "model.safetensors"

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
model_state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Download 99 MB .safetensors file on startup if missing
    if MODEL_URL and not os.path.exists(MODEL_PATH):
        print("Downloading 99 MB model from Hugging Face...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"Download complete ({size_mb:.1f} MB)")

    # 2. Load weights onto CPU
    print("Loading safetensors into RAM...")
    weights = load_file(MODEL_PATH, device="cpu")

    # TODO: Load `weights` into your PyTorch architecture here, e.g.:
    # my_model.load_state_dict(weights)
    # my_model.eval()
    # model_state["model"] = my_model
    model_state["tensor_count"] = len(weights)

    # 3. Free the temporary dictionary immediately to save ~99 MB RAM
    del weights
    gc.collect()
    print("Model ready!")
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace "*" with your frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionRequest(BaseModel):
    input_data: str

@app.get("/health")
def health_check():
    return {"status": "ok", "loaded": bool(model_state)}

@app.post("/predict")
def predict(req: PredictionRequest):
    try:
        # TODO: Replace with your real model inference using model_state["model"]
        output = f"Processed '{req.input_data}' ({model_state['tensor_count']} tensors loaded)"

        # Save input + output to Supabase
        res = supabase.table("predictions").insert({
            "input_data": req.input_data,
            "output_result": output,
        }).execute()

        return {"status": "success", "output": output, "record": res.data[0]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history")
def get_history():
    res = (
        supabase.table("predictions")
        .select("*")
        .order("created_at", desc=True)
        .limit(20)
        .execute()
    )
    return {"history": res.data}