import concurrent.futures as cf
import time
import numpy as np
import tritonclient.http as httpclient

URL = "localhost:8000"
MODEL = "ensemble"
TEXT = "This is a load test sentence for the ensemble."
WARMUP_REQUESTS = 20
REQUESTS_PER_CONCURRENCY = 50


def single_request(client):
    inp = httpclient.InferInput("TEXT", [1, 1], "BYTES")
    inp.set_data_from_numpy(np.array([[TEXT]], dtype=object))
    start = time.perf_counter()
    client.infer(
        MODEL,
        inputs=[inp],
        outputs=[httpclient.InferRequestedOutput("EMBEDDING")],
    )
    return time.perf_counter() - start


def worker(n_req):
    client = httpclient.InferenceServerClient(
        url=URL, connection_timeout=30.0, network_timeout=60.0
    )
    return [single_request(client) for _ in range(n_req)]


def run_experiment(concurrency):
    client = httpclient.InferenceServerClient(
        url=URL, connection_timeout=30.0, network_timeout=60.0
    )
    for _ in range(WARMUP_REQUESTS):
        single_request(client)

    start = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [
            ex.submit(worker, REQUESTS_PER_CONCURRENCY) for _ in range(concurrency)
        ]
        all_lat = []
        for f in cf.as_completed(futures):
            all_lat.extend(f.result())
    total_time = time.perf_counter() - start

    lat = np.array(all_lat) * 1000.0
    p50 = float(np.percentile(lat, 50))
    p95 = float(np.percentile(lat, 95))
    p99 = float(np.percentile(lat, 99))
    print(
        f"concurrency={concurrency}  count={len(lat)}  "
        f"throughput={len(lat)/total_time:.2f} obj/s "
        f"p50={p50:.2f}ms  p95={p95:.2f}ms  p99={p99:.2f}ms"
    )
    return {
        "concurrency": concurrency,
        "count": len(lat),
        "total_s": total_time,
        "throughput": len(lat) / total_time,
        "p50": p50,
        "p95": p95,
        "p99": p99,
    }


def main():
    results = []
    for c in (1, 4):
        results.append(run_experiment(c))
    with open("results.csv", "w") as f:
        f.write("concurrency,count,total_s,throughput_obj_s,p50_ms,p95_ms,p99_ms\n")
        for r in results:
            f.write(
                f"{r['concurrency']},{r['count']},{r['total_s']:.4f},"
                f"{r['throughput']:.2f},{r['p50']:.2f},{r['p95']:.2f},{r['p99']:.2f}\n"
            )
    print("wrote results.csv")


if __name__ == "__main__":
    main()