from typing import Optional, Dict, Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from pydantic import BaseModel

from combined_model import combined_model

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    if not combined_model.load_models():
        print("⚠️ Models not found. Please train models first.")
    else:
        print("✅ API ready for scouting requests")
    yield
    # Shutdown (cleanup if needed)
    pass

app = FastAPI(
    title="Comprehensive Football Scouting API",
    description="Combined International Potential & Market Value Predictor",
    lifespan=lifespan
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load models on startup
@app.on_event("startup")
async def startup_event():
    if not combined_model.load_models():
        print("⚠️ Models not found. Please train models first.")
    else:
        print("✅ API ready for scouting requests")


# Request/Response Models
class ScoutRequest(BaseModel):
    height: float
    age: int
    position: str
    foot: str
    league: str
    international_caps: Optional[int] = 0


class ComprehensiveResponse(BaseModel):
    player_profile: Dict[str, Any]
    international_potential: Dict[str, Any]
    market_value: Dict[str, Any]
    combined_score: Dict[str, Any]
    recommendation: str
    scouting_summary: str


# Available options for frontend
@app.get("/api/positions")
async def get_positions():
    return ["Attack", "Midfield", "Defender", "Goalkeeper"]


@app.get("/api/foot_options")
async def get_foot_options():
    return ["right", "left"]


@app.get("/api/leagues")
async def get_leagues():
    leagues = [
        "Italian League", "French League", "Serbian League", "Spanish League",
        "Dutch League", "Russian League", "Turkish League", "British League",
        "Belgian League", "American League", "Saudi League", "Argentinian League",
        "Mexican League", "Colombian League", "South Korean League", "Brazilian League",
        "German League", "Polish League", "Greek League", "Danish League"
    ]
    return sorted(leagues)


@app.post("/api/scout/comprehensive", response_model=ComprehensiveResponse)
async def scout_comprehensive(request: ScoutRequest):
    """Get comprehensive scouting report combining caps potential and market value"""
    try:
        result = combined_model.predict_comprehensive(
            height=request.height,
            age=request.age,
            position=request.position,
            foot=request.foot,
            league=request.league,
            international_caps=request.international_caps
        )

        return ComprehensiveResponse(
            player_profile=result['player_profile'],
            international_potential=result['international_potential'],
            market_value=result['market_value'],
            combined_score=result['combined_score'],
            recommendation=result['recommendation'],
            scouting_summary=result['scouting_summary']
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "models_loaded": combined_model.caps_model is not None}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)