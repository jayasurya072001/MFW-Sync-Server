import json
import threading
import time
from concurrent.futures import Future
from typing import Dict, Any, Optional
from kafka import KafkaProducer, KafkaConsumer
from kafka.errors import KafkaTimeoutError

from app.config import get_app_config

class KafkaClient:
    def __init__(self):
        self.config = get_app_config()
        self.producer = None
        self.consumer = None
        self.response_futures: Dict[str, Future] = {}
        self.lock = threading.Lock()
        self._init_producer()

    def _init_producer(self):
        """Initialize Kafka producer"""
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=self.config.kafka_broker,
                value_serializer=lambda v: json.dumps(v).encode('utf-8')
            )
            print(f"Kafka producer initialized with brokers: {self.config.kafka_broker}")
        except Exception as e:
            print(f"Failed to initialize Kafka producer: {e}")

    def send_message(self, topic: str, message: Dict[str, Any], key: Optional[str] = None) -> bool:
        """Send message to Kafka topic"""
        if not self.producer:
            print("Kafka producer not initialized")
            return False

        try:
            if key:
                self.producer.send(topic, value=message, key=key.encode('utf-8'))
            else:
                self.producer.send(topic, value=message)
            self.producer.flush()
            return True
        except KafkaTimeoutError:
            print(f"Failed to send message to topic {topic}: Timeout")
            return False
        except Exception as e:
            print(f"Failed to send message to topic {topic}: {e}")
            return False

    def start_consumer(self, topic: str, group_id: str):
        """Start Kafka consumer for responses"""
        def consumer_thread():
            try:
                self.consumer = KafkaConsumer(
                    topic,
                    bootstrap_servers=self.config.kafka_broker,
                    value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                    group_id=group_id,
                    auto_offset_reset="latest",
                    enable_auto_commit=True,
                )

                print(f"Started Kafka consumer for topic: {topic}")

                for message in self.consumer:
                    data = message.value
                    correlation_id = data.get("correlation_id")

                    if correlation_id:
                        with self.lock:
                            future = self.response_futures.get(correlation_id)
                            if future:
                                future.set_result(data)
                                print(f"Received response for correlation_id: {correlation_id}")

            except Exception as e:
                print(f"Error in Kafka consumer: {e}")

        thread = threading.Thread(target=consumer_thread, daemon=True)
        thread.start()

    def wait_for_response(self, correlation_id: str, timeout: int = 30) -> Optional[Dict[str, Any]]:
        """Wait for response with given correlation ID"""
        future = Future()

        with self.lock:
            self.response_futures[correlation_id] = future

        try:
            result = future.result(timeout=timeout)
            return result
        except TimeoutError:
            print(f"Timeout waiting for response with correlation_id: {correlation_id}")
            return None
        except Exception as e:
            print(f"Error waiting for response: {e}")
            return None
        finally:
            with self.lock:
                self.response_futures.pop(correlation_id, None)

    def close(self):
        """Close Kafka connections"""
        if self.producer:
            self.producer.close()
        if self.consumer:
            self.consumer.close()

# Global Kafka client instance
kafka_client = KafkaClient()
