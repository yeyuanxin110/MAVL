from mavl.benchmark import run_benchmark


if __name__ == "__main__":
    run_benchmark("crossgeo-sar-10m", "mavl_sar10m.pt", 4300, 86, batch_size=8)
