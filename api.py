import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent import build_crew, crew

app = FastAPI(title="E-commerce Order Agent API")


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Order agent API is running. POST your question to /ask"}


@app.post("/ask")
def ask(body: Question):
    try:
        active_crew = crew or build_crew()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    result = active_crew.kickoff(inputs={"question": body.question})
    return {"question": body.question, "answer": result.raw}
