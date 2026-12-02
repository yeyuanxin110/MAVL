from mavl.benchmark import run_benchmark


if __name__ == "__main__":
    run_benchmark("crossgeo-sar-submeter", "mavl_sar_submeter.pt", 5350, 107, batch_size=32)
