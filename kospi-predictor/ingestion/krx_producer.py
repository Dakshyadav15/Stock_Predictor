import time
import json
import random
from confluent_kafka import Producer
from datetime import datetime

class KRXFixProducer:
    def __init__(self, servers='localhost:9092'):
        self.producer = Producer({'bootstrap.servers': servers})
        self.kospi_topic = 'kospi-ticks'
        self.kosdaq_topic = 'kosdaq-ticks'

    def delivery_report(self, err, msg):
        if err is not None:
             print(f"Message delivery failed: {err}")
        else:
             pass # print(f"Delivered to {msg.topic()} [{msg.partition()}]")

    def mock_tick(self, is_kospi=True):
        tickers = ['005930', '000660', '035420'] if is_kospi else ['068270', '096770', '035720']
        return {
            'ticker': random.choice(tickers),
            'timestamp': datetime.now().isoformat(),
            'open': random.uniform(50000, 80000),
            'high': random.uniform(80000, 85000),
            'low': random.uniform(45000, 50000),
            'close': random.uniform(50000, 80000),
            'volume': random.randint(100, 5000),
            'bid': [random.uniform(50000, 80000) for _ in range(10)],
            'ask': [random.uniform(50000, 80000) for _ in range(10)]
        }

    def start_streaming(self):
        print("Starting KRX FIX stream (mock)...")
        try:
            while True:
                # Mocking high throughput
                for _ in range(10): 
                    tick_kospi = self.mock_tick(is_kospi=True)
                    self.producer.produce(self.kospi_topic, json.dumps(tick_kospi).encode('utf-8'), callback=self.delivery_report)
                
                for _ in range(5):
                    tick_kosdaq = self.mock_tick(is_kospi=False)
                    self.producer.produce(self.kosdaq_topic, json.dumps(tick_kosdaq).encode('utf-8'), callback=self.delivery_report)
                
                self.producer.poll(0)
                time.sleep(1) # 1 sec wait for stability
        except KeyboardInterrupt:
            pass
        finally:
            self.producer.flush()

if __name__ == '__main__':
    producer = KRXFixProducer()
    producer.start_streaming()
