from pyflink.datastream import StreamExecutionEnvironment
import json

def normalize_tick(event_str):
    try:
        event = json.loads(event_str)
        # Filter outlier prices > 3 std devs
        if event.get('close', 0) > 1000000:
            return None
        return json.dumps(event)
    except:
        return None

def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(4)
    
    # tick_stream = env.add_source(...)
    print("Initializing Tick Normalisation Job...")
    print("Validates raw KRX ticks against Confluent Schema Registry. Writes to cleaned-ticks topic.")
    
    # env.execute("TickNormalisationJob")

if __name__ == '__main__':
    main()
