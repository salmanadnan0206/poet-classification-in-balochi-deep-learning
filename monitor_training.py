#!/usr/bin/env python3
"""
Quick training monitor - checks if model is actually training
"""
import os
import time
import psutil

def monitor_training():
    # Find the training process
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if 'python' in proc.info['name'] and 'train_model.py' in ' '.join(proc.info['cmdline']):
                pid = proc.info['pid']
                process = psutil.Process(pid)
                
                print(f"✅ Training process found (PID: {pid})")
                print(f"\n📊 Resource Usage:")
                print(f"  CPU: {process.cpu_percent(interval=1):.1f}%")
                print(f"  Memory: {process.memory_info().rss / 1024**3:.2f} GB")
                print(f"  Running time: {time.time() - process.create_time():.0f} seconds")
                
                # Check if model directory has been created
                model_dir = "/home/rolex/Salman Adnan/HU Files/7th Semester/DL - Deep Learning/coding/output/model"
                if os.path.exists(model_dir) and os.listdir(model_dir):
                    print(f"\n✅ Model checkpoint saved! Training is progressing.")
                    files = os.listdir(model_dir)
                    print(f"  Files: {', '.join(files[:5])}")
                else:
                    print(f"\n⏳ No checkpoints yet - still training epoch 1")
                    print(f"  This is normal - first epoch on CPU takes 5-10 minutes")
                
                return
        except:
            continue
    
    print("❌ Training process not found")

if __name__ == "__main__":
    monitor_training()
