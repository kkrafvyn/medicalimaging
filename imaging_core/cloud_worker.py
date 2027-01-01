"""Distributed at-least-once worker with renewable, fenced PostgreSQL leases."""
from threading import Event, Thread
import logging


class CloudWorker:
    def __init__(self, queue, device, execute, *, lease_seconds=300):
        if device not in ('cpu', 'cuda') or not 3 <= lease_seconds <= 3600:
            raise ValueError('Invalid worker configuration')
        self.queue, self.device, self.execute = queue, device, execute
        self.lease = lease_seconds

    def run_once(self):
        row = self.queue.claim(self.device, self.lease)
        if row is None:
            return False
        job, model, key, token = row
        stop, lost = Event(), Event()

        def heartbeat():
            while not stop.wait(self.lease / 3):
                try:
                    if not self.queue.renew(job, token, self.lease):
                        lost.set()
                        return
                except Exception:
                    lost.set()
                    return

        thread = Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            result = self.execute(model, key, str(token))
            if lost.is_set() or not self.queue.finish(job, token, result):
                raise RuntimeError('Lease lost; result not published')
        except Exception:
            self.queue.fail(job, token)
            raise
        finally:
            stop.set()
            thread.join()
        return True

    def serve(self, stop, *, poll_seconds=2):
        if poll_seconds <= 0: raise ValueError('Invalid poll interval')
        while not stop.is_set():
            try:
                if self.run_once(): continue
            except Exception:
                # Model/transport messages may contain sensitive payload details.
                logging.error('Research worker attempt failed; retry is managed by the queue')
            stop.wait(poll_seconds)
