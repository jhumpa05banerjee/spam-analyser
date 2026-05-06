import os
import sys
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import contextlib

from hybrid_spam_system import train_hybrid_system, build_hybrid_vector

models = None
weights = None

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    global models, weights
    print("Training models... This might take a minute.")
    # Ensure spam.csv is accessible
    m, w, _, _ = train_hybrid_system('spam.csv')
    models = m
    weights = w
    print("Training complete!")
    yield
    print("Shutting down...")

app = FastAPI(lifespan=lifespan)

# Mount the static directory
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

class MessageRequest(BaseModel):
    message: str

@app.post("/predict")
async def predict(req: MessageRequest):
    global models, weights
    if not models or weights is None:
        return {"error": "Models not loaded yet."}
    
    msg = req.message
    vec = [build_hybrid_vector(msg)]
    
    p_lr = models['LR'].predict_proba(vec)[0, 1]
    p_mlp = models['MLP'].predict_proba(vec)[0, 1]
    p_nb = models['NB'].predict_proba(vec)[0, 1]
    
    final_prob = float((p_lr * weights[0]) + (p_mlp * weights[1]) + (p_nb * weights[2]))
    is_spam = final_prob > 0.5
    
    return {
        "is_spam": is_spam,
        "confidence": final_prob,
        "details": {
            "lr_prob": float(p_lr),
            "mlp_prob": float(p_mlp),
            "nb_prob": float(p_nb),
        },
        "contributions": {
            "LR": float(weights[0]),
            "MLP": float(weights[1]),
            "NB": float(weights[2])
        }
    }

@app.get("/")
async def root():
    return FileResponse("static/index.html")
