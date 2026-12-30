"""Timestamped latest-frame reader for the V10 environment."""
import time

def make_timestamped_reader(base_class):
    # Same receipt timestamps and buffer protocol as the tested Step 62.
    class TimestampedReader(base_class):
        def _receive(self):
            try:
                while not self.closed:
                    ok, frame = self.cap.read()
                    if not ok:
                        break
                    received = time.monotonic()
                    with self.condition:
                        self.frame = frame
                        self.sequence += 1
                        self.received_at = received
                        self.condition.notify_all()
            finally:
                with self.condition:
                    self.closed = True
                    self.condition.notify_all()

        def next(self, previous, timeout=2.0):
            deadline = time.monotonic() + timeout
            with self.condition:
                while self.sequence == previous and not self.closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self.condition.wait(remaining)
                if self.sequence != previous and self.frame is not None:
                    self.selected_stamp = self.received_at
                    return self.sequence, self.frame.copy()
                return previous, None
    return TimestampedReader

