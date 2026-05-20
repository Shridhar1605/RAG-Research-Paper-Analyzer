from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import shutil
from .rag_pipeline import build_index, ask_question

app = FastAPI()

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = f"uploaded_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    build_index(file_path)

    return {"message": "PDF processed successfully"}

@app.get("/ask")
async def ask(query: str):
    try:
        answer = ask_question(query)
        return answer
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)