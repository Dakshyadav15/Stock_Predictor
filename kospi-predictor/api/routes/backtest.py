from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel
from uuid import uuid4

router = APIRouter()

class BacktestConfig(BaseModel):
    strategy: str
    start_date: str
    end_date: str

def mock_lean_job(job_id, config):
    print(f"Running backtest {job_id} for strategy {config.strategy}")

@router.post('/backtest/run')
async def run_backtest(config: BacktestConfig, bg_tasks: BackgroundTasks):
    job_id = str(uuid4())
    bg_tasks.add_task(mock_lean_job, job_id, config)
    return {'job_id': job_id, 'status': 'queued'}
