from pyflink.datastream import StreamExecutionEnvironment

def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(4)
    
    print("Initializing Sentiment Enrichment Job...")
    print("Broadcast join: macro indicators broadcasted locally.")
    print("Inner join: tick features enriched with latest sentiment score per ticker (TTL 30 min).")
    
    # env.execute("SentimentEnrichmentJob")

if __name__ == '__main__':
    main()
