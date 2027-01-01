"""Bounded immutable object transport. Use synthetic/deidentified research inputs."""
import hashlib
import re
from uuid import UUID


class GCSObjects:
    def __init__(self, bucket, *, max_bytes=64*1024*1024):
        if max_bytes <= 0: raise ValueError('Invalid object limit')
        self.bucket, self.max_bytes = bucket, max_bytes

    def read_input(self, digest):
        if not re.fullmatch('[a-f0-9]{64}', digest): raise ValueError('Invalid digest')
        blob = self.bucket.blob('inputs/'+digest)
        blob.reload()
        if blob.size is None or not 0 < blob.size <= self.max_bytes:
            raise ValueError('Input exceeds object limit')
        # Pin the generation seen by metadata lookup, including during retries.
        data = blob.download_as_bytes(if_generation_match=int(blob.generation),
                                      start=0, end=self.max_bytes)
        if len(data)>self.max_bytes or hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Input digest mismatch or object limit exceeded')
        return data

    def write_result(self, model, digest, attempt, data):
        UUID(attempt)
        if not re.fullmatch('[a-f0-9]{64}', digest): raise ValueError('Invalid digest')
        if not isinstance(data, bytes) or not 0 < len(data) <= self.max_bytes:
            raise ValueError('Invalid result size')
        model_key = hashlib.sha256(model.encode()).hexdigest()
        key = f'results/{model_key}/{digest}/{attempt}'
        self.bucket.blob(key).upload_from_string(data, if_generation_match=0,
                                                content_type='application/octet-stream')
        return key


class ObjectExecutor:
    """Model handlers accept verified bytes and return bytes; never deserialize pickle."""
    def __init__(self, objects, handlers):
        self.objects, self.handlers = objects, dict(handlers)

    def __call__(self, model, digest, attempt):
        if model not in self.handlers: raise ValueError('Unregistered immutable model')
        result = self.handlers[model](self.objects.read_input(digest))
        return self.objects.write_result(model, digest, attempt, result)
