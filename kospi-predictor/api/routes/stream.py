from fastapi import APIRouter, WebSocket
import asyncio

router = APIRouter()

@router.websocket('/stream/ws')
async def websocket_stream(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            # Mocking streaming tick results to client
            await asyncio.sleep(2)
            await ws.send_json({'ticker': '005930', 'signal': 'UP', 'confidence': 0.82})
    except Exception as e:
        print(f"WebSocket disconnected: {e}")
