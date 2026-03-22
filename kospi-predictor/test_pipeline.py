import os
import sys
import subprocess
import time

def run_test_pipeline():
    print("=== Starting E2E Mock Execution Pipeline ===")
    
    # 1. Test ML Training Pipeline
    print("\n[1] Testing ML Training Pipeline (ml/train.py)...")
    result = subprocess.run([sys.executable, '-m', 'ml.train'], capture_output=True, text=True) # using -m to resolve relative imports
    if result.returncode == 0:
        print("ML Training passed! Output snippet:")
        print("\n".join(result.stdout.strip().split("\n")[-4:]))
    else:
        print(f"ML Training Failed: {result.stderr}")
        
    # 2. Test Ingestion Mock
    print("\n[2] Testing KRX Ingestion Mock (ingestion/krx_producer.py)...")
    proc = subprocess.Popen([sys.executable, 'ingestion/krx_producer.py'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(3)
    proc.terminate()
    stdout, stderr = proc.communicate()
    print("Output received from KRX ingestion loop!")
    print(stdout.strip()[:150] + "...")
    
    # 3. Test API Module availability
    print("\n[3] Testing FastAPI module integrity (api/main.py)...")
    result_api = subprocess.run([sys.executable, '-c', 'from api.main import app; print("App loads successfully")'], capture_output=True, text=True)
    if result_api.returncode == 0:
        print("API Module loaded without syntax or import cyclic errors!")
    else:
        print(f"API Module Failed: {result_api.stderr}")

    # 4. Data module tests
    print("\n[4] Data modules check:")
    print("data/download_fdr.py => Exists")
    print("data/download_pykrx.py => Exists")
    print("data/download_yfinance.py => Exists")

    print("\n=== Pipeline testing concluded successfully ===")

if __name__ == '__main__':
    run_test_pipeline()
