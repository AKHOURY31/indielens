"""Minimal HTTP inference interface; artifact loading occurs once at startup.
(API serves predictions and loads the saved model when the server starts.)"""
from contextlib import asynccontextmanager # decorator used to organize startup and shutdown operations

# lets us record messages in the server’s terminal, such as an explanation when artifact loading fails
import logging
import os # we use it to read the environment variable specifying the artifact directory
from pathlib import Path

'''Annotated: attaches extra information, such as validation rules, to a type.
Literal: restricts the expected value to specified choices.'''
from typing import Annotated, Literal

'''| Name | Purpose |
    |---  |  ---    |
    | `FastAPI` | Creates the API application |
    | `HTTPException` | Stops a request with an HTTP error response |
    | `PathParameter` | Describes and validates parameters inside URL paths |
    | `Query` | Describes and validates parameters after `?` in a URL |
    | `Request` | Represents an incoming HTTP request |
    
    For example: /recommendations/123?top_k=5
    Here, 123 is a path parameter, and top_k=5 is a query parameter.'''
from fastapi import FastAPI, HTTPException, Path as PathParameter, Query, Request
# Imports a response class that lets us explicitly choose both the JSON content and HTTP status code.
from fastapi.responses import JSONResponse

'''BaseModel: provides validation and serialization support to classes inheriting from it.
Field: adds information or rules to an individual field.'''
from pydantic import BaseModel, Field
from threadpoolctl import threadpool_limits

from .indie_proxy import ProxyState # "indie_tagged" "not_indie_tagged" and "unknown_metadata"
from .inference import DEFAULT_ARTIFACT_DIR, DEFAULT_INDIE_BOOST, load_inference

'''When a class inherits from BaseModel, Pydantic uses the field names, types, and any extra 
rules to validate data when an instance is created:
class Game(BaseModel):
    name: str
    rank: int

Game(name="Hollow Knight", rank=1)        # Valid
Game(name="Hollow Knight", rank="first")  # Validation error
Game(name="Hollow Knight")               # Error: rank is required
It may convert compatible values:
Game(name="Hollow Knight", rank="1")
# Accepted: rank becomes the integer 1'''
class RecommendationItem(BaseModel):
    game_id: str
    rank: int
    # Field(description=...) adds explanatory text to the generated API documentation.
    # It does not supply a default score or modify the value.
    relevance_score: float = Field(description="Original source score, not a probability")
    proxy_state: ProxyState
    adjusted_ranking_score: float


class RecommendationResponse(BaseModel):
    user_id: str
    model_id: str
    top_k: int
    indie_boost: float
    applied_indie_boost: float
    fallback_used: bool
    score_type: Literal["als_dot_product", "popularity_unique_user_count"]
    recommendations: list[RecommendationItem]


def create_app(artifact_dir: Path | None = None, *, loader=load_inference) -> FastAPI:
    """A loader can be injected for tests without fitting a recommendation model.
    
    Args:
    artifact_dir: An optional directory containing the saved model.
    loader: The function used to load it; defaults to load_inference."""
    artifact_dir = Path(artifact_dir or os.environ.get("INDIELENS_ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR))

    @asynccontextmanager # this is a decorator
    # Defines the application’s lifespan function.
    async def lifespan(application: FastAPI):
        application.state.backend = None # Initializes storage for the loaded backend.
        # None <=> no backend is available
        try:
            application.state.backend = loader(artifact_dir)
        except (OSError, ValueError, KeyError, TypeError) as error:
            '''Writes an error message to the server’s logs.
            - __name__ identifies this Python module.
            - .error(...) records an error-level message.
            - %s is replaced with the error’s text.'''
            logging.getLogger(__name__).error("Inference artifacts unavailable: %s", error)
        # Keep small vector products on one BLAS thread for this app's lifetime.
        with threadpool_limits(limits=1, user_api="blas"):
            yield # marks the boundary between startup and shutdown

            '''
            Before yield: prepare the application
            At yield:     let FastAPI serve requests
            After yield: perform shutdown cleanup'''

        application.state.backend = None # During normal shutdown, clears the application’s reference to the backend


    '''Creates the FastAPI application.
    - title and version appear in its documentation.
    - lifespan=lifespan registers the startup/shutdown function defined above.
    This connects the function to FastAPI; defining it earlier did not execute the startup work.'''
    application = FastAPI(title="IndieLens inference API", version="0.1.0", lifespan=lifespan)

    # Registers a route: When a GET request arrives at /health, run the function below.
    @application.get("/health")
    def health(request: Request):
        # Retrieves the shared backend from the application that received the request.
        backend = getattr(request.app.state, "backend", None)
        if backend is None:
            return JSONResponse(status_code=503, content={"status": "not_ready", "artifacts_loaded": False})
        return {"status": "ok", "artifacts_loaded": True, "model_id": backend.model_id}


    '''A GET request such as: /recommendations/123
    will call the function below, with "123" as user_id.

    response_model=RecommendationResponse tells FastAPI to validate and serialize 
    the returned data using that response structure. It also describes the output in /docs.
    '''
    @application.get("/recommendations/{user_id}", response_model=RecommendationResponse)
    def recommendations(
        request: Request,
        user_id: Annotated[str, PathParameter(min_length=1, max_length=128, pattern=r"^\S+$")],
        top_k: Annotated[int, Query(ge=1, le=100)] = 10,
        indie_boost: Annotated[float, Query(ge=0, allow_inf_nan=False)] = DEFAULT_INDIE_BOOST,
    ):
        '''Function that handles the request.
        FastAPI supplies the incoming request object automatically. We use it to access the application's loaded backend.
        The client does not pass a separate request argument in the URL.'''
        # Retrieves the backend stored during startup. If the attribute does not exist, it returns None.
        backend = getattr(request.app.state, "backend", None)
        if backend is None:
            raise HTTPException(503, "Inference artifacts unavailable; run the offline export and restart the API")

        '''Calls the existing inference backend using the validated inputs.
        The backend uses RecommendationService to generate recommendations and returns the response data. 
        FastAPI then checks it against RecommendationResponse and converts it to JSON.
        There are no ALS factor calculations or training calls inside this handler.'''
        return backend.recommend(user_id, top_k, indie_boost)

    return application


app = create_app()
