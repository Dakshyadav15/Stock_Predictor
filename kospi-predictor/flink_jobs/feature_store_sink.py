from pyflink.datastream import StreamExecutionEnvironment

def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(4)
    
    print("Initializing Feature Store Sink Job...")
    print("Dual sink operation:")
    print("1. Redis HSET with 1-hour TTL for ultra-fast model inference.")
    print("2. TimescaleDB insert for long-term storage and retraining.")
    
    # env.execute("FeatureStoreSinkJob")

if __name__ == '__main__':
    main()
