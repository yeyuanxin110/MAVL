from mavl.benchmark import run_benchmark


if __name__ == "__main__":
    run_benchmark("crossgeo-sar-3m", "mavl_sar3m.pt", 5250, 105, batch_size=32)
