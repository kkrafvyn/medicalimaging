"""Bounded concurrent scheduling using declared peak memory estimates."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

@dataclass(frozen=True)
class Job:
    key: str
    peak_bytes: int
    run: object


def execute(jobs, budget_bytes, workers=2):
    jobs=list(jobs)
    if budget_bytes<=0 or workers<1 or len({j.key for j in jobs})!=len(jobs):
        raise ValueError('Invalid scheduling configuration')
    if any(j.peak_bytes<=0 or j.peak_bytes>budget_bytes for j in jobs):
        raise ValueError('Job exceeds budget')
    results={}; failures={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while jobs:
            batch=[]; used=0
            for job in jobs[:]:
                if len(batch)<workers and used+job.peak_bytes<=budget_bytes:
                    batch.append(job); used+=job.peak_bytes; jobs.remove(job)
            futures=[(j,pool.submit(j.run)) for j in batch]
            for job,future in futures:
                try: results[job.key]=future.result()
                except Exception as exc: failures[job.key]=type(exc).__name__
    return results, failures
