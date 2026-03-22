from fastapi import APIRouter

router = APIRouter()

@router.get('/predict/{ticker}')
async def get_prediction(ticker: str):
    # Mock pulling from Redis features -> ModelFactory inference -> JSON
    return {'ticker': ticker, 'signal': 'UP', 'confidence': 0.82}
