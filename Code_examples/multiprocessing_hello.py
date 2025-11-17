#!/usr/bin/env python3
"""
Simple demonstration of Python multiprocessing module.
Shows basic syntax for parallel execution.
"""

import multiprocessing as mp
import time
import os

def worker(worker_id):
    """
    A simple worker function that runs in a separate process.

    Args:
        worker_id: Identifier for this worker
    """
    print(f"Worker {worker_id} started (PID: {os.getpid()})")
    time.sleep(1)  # Simulate some work
    print(f"Worker {worker_id} finished")
    return f"Result from worker {worker_id}"

def main():
    print(f"Main process PID: {os.getpid()}")
    print(f"Number of CPU cores: {mp.cpu_count()}")
    print()

    # Create a pool of 4 worker processes
    num_workers = 4
    print(f"Creating pool with {num_workers} workers...")

    with mp.Pool(processes=num_workers) as pool:
        # Map the worker function to a list of inputs
        # This will execute in parallel
        results = pool.map(worker, range(1, 9))  # Process items 1-8

    print()
    print("All workers completed!")
    print(f"Results: {results}")

if __name__ == "__main__":
    main()
