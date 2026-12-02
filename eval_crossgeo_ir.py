from mavl.benchmark import run_benchmark


if __name__ == "__main__":
    run_benchmark("crossgeo-ir", "mavl_ir.pt", 2300, 46, batch_size=16)
