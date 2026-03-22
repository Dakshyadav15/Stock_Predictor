import time
import json
from confluent_kafka import Producer
from datetime import datetime
import random

class BOKMacroFetcher:
    def __init__(self, servers='localhost:9092'):
        self.producer = Producer({'bootstrap.servers': servers})
        self.topic = 'macro-updates'

    def delivery_report(self, err, msg):
        if err is not None:
             print(f"Message delivery failed: {err}")

    def fetch_daily_indicators(self):
        # Mocking Bank of Korea API call
        indicators = [
            {'indicator_type': 'Interest Rate', 'value': 3.50, 'currency': 'KRW'},
            {'indicator_type': 'KRW/USD FX', 'value': 1350.50, 'currency': 'KRW'},
            {'indicator_type': 'CPI', 'value': 114.2, 'currency': 'KRW'}
        ]
        
        updates = []
        for ind in indicators:
             ind['timestamp'] = datetime.now().isoformat()
             updates.append(ind)
             
        return updates

    def start_fetching(self):
        print("Starting BOK Macro Fetcher...")
        try:
            while True:
                updates = self.fetch_daily_indicators()
                for update in updates:
                     self.producer.produce(self.topic, json.dumps(update).encode('utf-8'), callback=self.delivery_report)
                self.producer.poll(0)
                time.sleep(3600) # Hourly updates
        except KeyboardInterrupt:
            pass
        finally:
            self.producer.flush()

if __name__ == '__main__':
    fetcher = BOKMacroFetcher()
    fetcher.start_fetching()
