"""Every action of the agent is written to a JSON Lines log file,
so a run can be checked afterwards line by line."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path


class RunLogger:
    def __init__(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = log_dir / f"run_{stamp}.jsonl"
        self._t0 = time.time()

    def log(self, event: str, **data) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - self._t0, 2),
            "event": event,
            **data,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        short = ", ".join(f"{k}={v}" for k, v in data.items() if not isinstance(v, (list, dict)))
        print(f"[{record['elapsed_s']:>7.1f}s] {event}" + (f"  {short}" if short else ""))
