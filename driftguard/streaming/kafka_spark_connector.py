"""
Apache Kafka & Spark Structured Streaming Integration Layer for DriftGuard.
Simulates production-grade Kafka event topic consumption and Spark Structured Streaming micro-batch window processing.
"""

from typing import Dict, Any, List, Optional
import time
import json
import numpy as np
import pandas as pd


class KafkaStreamConnector:
    """Simulates Apache Kafka event broker, topic ingestion, and message serialization."""

    def __init__(self, topic: str = "driftguard_live_events", bootstrap_servers: str = "localhost:9092"):
        self.topic = topic
        self.bootstrap_servers = bootstrap_servers
        self.buffer: List[Dict[str, Any]] = []
        self.offset = 0

    def produce_event(self, event_data: Dict[str, Any]) -> Dict[str, Any]:
        """Produces a JSON message to Kafka topic with metadata offset."""
        payload = {
            "topic": self.topic,
            "partition": 0,
            "offset": self.offset,
            "timestamp": time.time(),
            "payload": event_data
        }
        self.buffer.append(payload)
        self.offset += 1
        return payload

    def consume_batch(self, batch_size: int = 100) -> List[Dict[str, Any]]:
        """Consumes a micro-batch of events from Kafka buffer."""
        consumed = self.buffer[:batch_size]
        self.buffer = self.buffer[batch_size:]
        return [msg["payload"] for msg in consumed]


class SparkStreamingProcessor:
    """Simulates Spark Structured Streaming micro-batch sliding window processing."""

    def __init__(self, window_duration_sec: int = 300, slide_duration_sec: int = 60):
        self.window_duration = window_duration_sec
        self.slide_duration = slide_duration_sec
        self.micro_batch_count = 0

    def process_micro_batch(self, batch_records: List[Dict[str, Any]]) -> pd.DataFrame:
        """Applies Spark structured transformations & schemas on micro-batch records."""
        self.micro_batch_count += 1
        if not batch_records:
            return pd.DataFrame()

        df = pd.DataFrame(batch_records)
        df["_spark_ingest_time"] = time.time()
        df["_spark_micro_batch_id"] = self.micro_batch_count
        return df
