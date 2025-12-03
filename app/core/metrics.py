from prometheus_client import Counter, Histogram, Gauge, generate_latest
import psutil
import time
import threading

# Prometheus Metrics
REQUEST_COUNT = Counter(
    'fastapi_app_requests_total',
    'Total number of requests received'
)

REQUEST_LATENCY = Histogram(
    'fastapi_app_request_duration_seconds',
    'Request latency in seconds',
    buckets=(0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5)
)

CPU_USAGE = Gauge(
    'fastapi_app_cpu_percent',
    'CPU usage percent of this instance'
)

MEMORY_USAGE = Gauge(
    'fastapi_app_memory_usage_bytes',
    'Memory usage in bytes of this instance'
)

def collect_system_metrics():
    """Collect system metrics in background"""
    while True:
        CPU_USAGE.set(psutil.cpu_percent(interval=1))
        MEMORY_USAGE.set(psutil.virtual_memory().used)
        time.sleep(5)

# Start metrics collection thread
metrics_thread = threading.Thread(target=collect_system_metrics, daemon=True)
metrics_thread.start()

def get_metrics():
    """Get current metrics"""
    return generate_latest()
