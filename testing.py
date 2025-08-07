import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import requests



import shutil
import os
import json
import uuid
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import model_from_json
from sqlalchemy import Column, Integer, String, Text, create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from chatbot import AgriScanChatbot  # Import your chatbot class



# --- CONFIGURATION ---
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- APP INIT ---
app = FastAPI()



# Update your CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173",  # If your frontend runs on port 3000
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://127.0.0.1:5173"
],  # Add both localhost and IP
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],  # Explicitly list allowed methods
    allow_headers=["*"],
    expose_headers=["*"]
)



@app.get("/")
def root():
    return {"message": "AgriScan backend running"}

# --- DATABASE SETUP ---
Base = declarative_base()
engine = create_engine("sqlite:///./agriscan.db")
SessionLocal = sessionmaker(bind=engine)

class History(Base):
    __tablename__ = "history"
    id = Column(Integer, primary_key=True)
    user_email = Column(String, default="anonymous")  # Dummy user
    image_name = Column(String)
    prediction = Column(String)
    raw_scores = Column(Text)

Base.metadata.create_all(bind=engine)

# --- MODEL LOADING ---
with open("model/agroscanmodel1_architecture.json") as f:
    model = model_from_json(f.read())



model.load_weights("model/agroscanmodel1_weights.weights.h5")
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])



with open("maize_plant_diseases_info.json") as f:
    try:
        disease_info = json.load(f)
        print("Successfully loaded disease info")
        print("Available diseases:", list(disease_info.keys()))
    except json.JSONDecodeError as e:
        print("Error loading JSON:", e)

label_map = {
    0: "maize_ear_rot",
    1: "maize_grasshopper",
    2: "Maize_fall_armyworm",
    3: "maize_leaf_beetle",
    4: "maize_healthy",
    5: "maize_lethal_necrosis",
    6: "maize_leaf_blight",
    7: "maize_leaf_spot",
    8: "Maize_streak_virus",
    9: "maize_nutrient_deficiency",
    10: "maize_rust",
    11: "maize_smuts",
}

# --- HELPERS ---
def preprocess_image(file_path):
    img = cv2.imread(file_path)
    img = cv2.resize(img, (244, 244))
    return np.expand_dims(img, axis=0)

def predict_image(image_path):
    img = preprocess_image(image_path)
    preds = model.predict(img)
    pred_index = int(np.argmax(preds))
    pred_label = label_map[pred_index]
    return pred_label, preds.tolist()[0]

# --- ROUTES ---

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    print(f"Received request method: {request.method}")
    print(f"Request headers: {dict(request.headers)}")
    print(f"File content type: {file.content_type}")
    
    if not file:
        raise HTTPException(status_code=400, detail="No file provided")

    try:
        # Verify file content_type
        content_type = file.content_type
        if not content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")

        file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}_{file.filename}")
        print(f"Saving file to: {file_path}")  # Debug log

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        prediction, raw = predict_image(file_path)

        db = SessionLocal()
        db.add(History(
            user_email="anonymous",
            image_name=file.filename,
            prediction=prediction,
            raw_scores=json.dumps(raw)
        ))
        db.commit()

        return JSONResponse({
            "filename": file.filename,
            "prediction": prediction,
            "probabilities": {label_map[i]: float(p) for i, p in enumerate(raw)},
            "info": disease_info.get(prediction, {})
        })

    except Exception as e:
        print(f"Error processing request: {str(e)}")  # Debug log
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    results = []
    db = SessionLocal()
    for file in files:
        path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}_{file.filename}")
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        prediction, raw = predict_image(path)
        results.append({
            "filename": file.filename,
            "prediction": prediction,
            "probabilities": {label_map[i]: float(p) for i, p in enumerate(raw)},
            "info": disease_info.get(prediction, {})
        })
        db.add(History(user_email="anonymous", image_name=file.filename, prediction=prediction, raw_scores=json.dumps(raw)))
    db.commit()
    return results

from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

chatbot = AgriScanChatbot(api_key=api_key)

from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str # Ensure this matches what your frontend sends
    # Add target_lang here if you're sending it
    target_lang: Optional[str] = "en" # To align with frontend's currentChatMessage

class ChatResponse(BaseModel):
    response: str
    status: str = "success" # Assuming you always want a status

    language: str = "en" # Default, or set dynamically from backend's processing

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(chat_request: ChatRequest):
    try:
        # Generate response using the chatbot
        response = chatbot.generate_response(
            user_input=chat_request.message,

        )

        return ChatResponse(
            response=response,
            status="success"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred: {str(e)}"
        )


# Health check endpoint for the chatbot service


# Pydantic model for the translation request
from deep_translator import GoogleTranslator
from typing import Optional, Dict, List, Union
from fastapi import HTTPException

# Define supported languages
SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "fr": "French",
    "yo": "Yoruba",
    "ha": "Hausa",
    "ar": "Arabic",
    "es": "Spanish"
}


class TranslateRequest(BaseModel):
    text: Union[str, List[str]]
    target_lang: str
    source_lang: Optional[str] = "en"


class TranslateResponse(BaseModel):
    translated_text: Union[str, List[str]]
    detected_language: Optional[str] = None


@app.post("/translate")
async def translate_text(request: TranslateRequest):
    try:
        # Initialize translator
        translator = GoogleTranslator(
            source=request.source_lang,
            target=request.target_lang
        )

        # Handle both single text and array of texts
        if isinstance(request.text, list):
            # Filter out empty strings and join with newlines
            text_to_translate = '\n'.join(filter(None, request.text))
            if not text_to_translate:
                return TranslateResponse(translated_text=[])

            # Translate the combined text
            translated = translator.translate(text=text_to_translate)
            # Split back into array
            translated_array = translated.split('\n') if translated else []
            return TranslateResponse(translated_text=translated_array)
        else:
            # Handle single string translation
            if not request.text:
                return TranslateResponse(translated_text="")

            translated = translator.translate(text=request.text)
            return TranslateResponse(translated_text=translated)

    except Exception as e:
        print(f"Translation error: {str(e)}")  # For debugging
        raise HTTPException(
            status_code=500,
            detail=f"Translation failed: {str(e)}"
        )


@app.get("/history")
def get_history():
    db = SessionLocal()
    rows = db.query(History).all()
    return [
        {"filename": row.image_name, "prediction": row.prediction, "scores": json.loads(row.raw_scores)}
        for row in rows
    ]


@app.get("/test")
async def test_endpoint():
    return {"status": "ok", "message": "Server is running"}

# # app.mount("/app", StaticFiles(directory="../frontend/dist", html=True), name="static")
# @app.get("/{full_path:path}")
# async def serve_frontend(full_path: str):
#     return FileResponse("../frontend/dist/index.html")


# --- RUN ---
if __name__ == "__main__":
    uvicorn.run("testing:app", host="127.0.0.1", port=8000)