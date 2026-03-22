import time
import json
import random
from confluent_kafka import Producer
from datetime import datetime

class NewsScraper:
    def __init__(self, servers='localhost:9092'):
        self.producer = Producer({'bootstrap.servers': servers})
        self.topic = 'sentiment-stream'

    def delivery_report(self, err, msg):
        if err is not None:
             print(f"Message delivery failed: {err}")

    def scrape_naver_news(self):
        # Mocking BeautifulSoup scraping logic
        headlines = [
            "Samsung Electronics reports Record Profits",
            "SK Hynix faces supply chain issues",
            "NAVER announces new AI model",
            "Celltrion expands to new pharmaceutical markets"
        ]
        
        tickers = {
            "Samsung": "005930",
            "SK Hynix": "000660",
            "NAVER": "035420",
            "Celltrion": "068270"
        }

        headline = random.choice(headlines)
        mentions = [tickers[key] for key in tickers if key in headline]

        return {
            'headline': headline,
            'ticker_mentions': mentions,
            'score': round(random.uniform(0.0, 1.0), 4),
            'timestamp': datetime.now().isoformat(),
            'source': 'Naver Finance'
        }

    def start_scraping(self):
        print("Starting News Scraper...")
        try:
            while True:
                news_event = self.scrape_naver_news()
                self.producer.produce(self.topic, json.dumps(news_event).encode('utf-8'), callback=self.delivery_report)
                self.producer.poll(0)
                time.sleep(15) # New article every 15 secs
        except KeyboardInterrupt:
            pass
        finally:
            self.producer.flush()

if __name__ == '__main__':
    scraper = NewsScraper()
    scraper.start_scraping()
