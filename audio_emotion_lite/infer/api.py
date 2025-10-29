from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import tempfile
import os

from .predictor import CNNPredictor, RFPredictor

app = FastAPI(title="audio-emotion-lite API")


@app.on_event("startup")
def startup():
    # Lazy-init; paths can be provided per request
    pass


@app.post("/predict/cnn")
async def predict_cnn(files: List[UploadFile] = File(...), checkpoint: Optional[str] = Form(None), onnx_path: Optional[str] = Form(None)):
    predictor = CNNPredictor(checkpoint=checkpoint, onnx_path=onnx_path)
    tmp_paths = []
    try:
        for f in files:
            fd, path = tempfile.mkstemp(suffix=os.path.splitext(f.filename)[-1] or ".wav")
            with os.fdopen(fd, "wb") as out:
                out.write(await f.read())
            tmp_paths.append(path)
        results = predictor.predict_batch(tmp_paths)
        return JSONResponse(content={"results": results})
    finally:
        for p in tmp_paths:
            try:
                os.remove(p)
            except OSError:
                pass


@app.post("/predict/rf")
async def predict_rf(files: List[UploadFile] = File(...), joblib_path: str = Form(...)):
    predictor = RFPredictor(joblib_path)
    tmp_paths = []
    try:
        for f in files:
            fd, path = tempfile.mkstemp(suffix=os.path.splitext(f.filename)[-1] or ".wav")
            with os.fdopen(fd, "wb") as out:
                out.write(await f.read())
            tmp_paths.append(path)
        results = predictor.predict_batch(tmp_paths)
        return JSONResponse(content={"results": results})
    finally:
        for p in tmp_paths:
            try:
                os.remove(p)
            except OSError:
                pass
