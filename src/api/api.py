from fastapi import FastAPI, Query, HTTPException, Response, Header, Body
import pandas as pd
from pydantic import BaseModel

import src.features.build_features


api = FastAPI(
    title="Train & Predict API",
    description="API for training an new model and predict the weather based on your inputs.",
    version="1.0.0"
)

@api.get('/health', summary="Check API availability", tags=["Health"])
def check_health():
    """Checks whether the API is functional."""
    return {"status": "ok"}

class Question(BaseModel):
    question: str
    subject: str
    correct: str
    use: str
    responseA: str
    responseB: str
    responseC: str
    responseD: str | None = None

""" @api.post(
    '/training',
    summary="Create a new question",
    tags=["Administration"],
    status_code=201,
    responses={
        201: {"description": "Question successfully created"},
        401: {"description": "Invalid or missing credentials"},
        403: {"description": "Admin privileges required"}
    }
)
def create_question(
    question: Question = Body(
        ...,
        description="New multiple-choice question to be added to the database"
    ),
    authorization: str | None = Header(
        None,
        description="Administrator credentials in the format Basic username:password"
    )
):
    Creates a new question and saves it to the database.
    Only authenticated users with administrator privileges
    are allowed to create new questions.
    
    #Authenticate user
    username = authenticate(authorization)

    #Check admin privileges
    if username != "admin":
        raise HTTPException(
            status_code=403,
            detail="Admin privileges required"
        )
    
    db = load_db()
    new_question = pd.DataFrame([question.model_dump()])
    db = pd.concat([db, new_question], ignore_index=True)
    db.to_excel(para.path_excel, index=False)

    return {"message": "Question successfully created"} """