from fastapi import FastAPI
from .routes import predict, recommend, backtest, stream

app = FastAPI(title='KOSPI/KOSDAQ Predictor', version='1.0')

app.include_router(predict.router, tags=["Predictions"])
app.include_router(recommend.router, tags=["Recommendations"])
app.include_router(backtest.router, tags=["Backtesting"])
app.include_router(stream.router, tags=["Streaming"])

@app.get("/")
def health_check():
    return {"status": "healthy"}
