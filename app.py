from langGraph_backend import workflow
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uuid

class QueryRequest(BaseModel):
    query: str
    schema: dict
    user_json: list[dict]
    session_id: str | None = None

class QueryResponse(BaseModel):
    session_id: str
    result: dict


app = FastAPI(title="AskDB.AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/askdb", response_model=QueryResponse)
async def ask_database(request: QueryRequest):
    """
    This endpoint processes a natural language query,
    generates SQL, executes it, summarizes results, and plans visualization.
    """

    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = workflow.invoke(
            {
                "query": request.query,
                "schema": request.schema,
                "user_json": request.user_json,
            },
            config= {"configurable": {"thread_id": session_id}},
    )
        return QueryResponse(session_id=session_id, result=result)

    except Exception as e:
        return QueryResponse(session_id=session_id, result={"error": str(e)})
