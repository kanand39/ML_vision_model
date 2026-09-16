"""
NovaDet Benchmark Tracker.

Persists benchmark results across runs, determines if current run is best,
and provides data for plot generation.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import BENCHMARK_FILE


@dataclass
class RunResult:
    """Single training run result."""
    run_id: int
    timestamp: str
    duration_seconds: float
    epoch: int
    avg_loss: float
    final_loss: float
    mAP: float
    fps: float
    model_size_mb: float
    lr: float
    per_class_ap: dict = None
    
    def to_dict(self) -> dict:
        return asdict(self)


class BenchmarkTracker:
    """
    Tracks and persists benchmark results across training runs.
    
    Determines when benchmarks are good enough for production push.
    """
    
    def __init__(self, path: str = None):
        self.path = path or str(BENCHMARK_FILE)
        self.results: list[RunResult] = []
        self._load()
    
    def _load(self):
        """Load existing results from disk."""
        if Path(self.path).exists():
            with open(self.path) as f:
                data = json.load(f)
            self.results = []
            for d in data:
                # Filter to only valid RunResult fields
                valid_fields = RunResult.__dataclass_fields__.keys()
                filtered = {k: v for k, v in d.items() if k in valid_fields}
                try:
                    self.results.append(RunResult(**filtered))
                except TypeError:
                    pass
    
    def save(self):
        """Persist results to disk."""
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'w') as f:
            json.dump([r.to_dict() for r in self.results], f, indent=2)
    
    def add_result(self, result: RunResult):
        """Add a new run result."""
        self.results.append(result)
        self.save()
    
    def get_best_result(self) -> RunResult | None:
        """Get the run with the highest mAP."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: r.mAP)
    
    def is_new_best(self, result: RunResult) -> bool:
        """Check if the new result beats the previous best."""
        best = self.get_best_result()
        if best is None:
            return True
        return result.mAP > best.mAP
    
    def get_mAP_history(self) -> list[float]:
        """Get mAP values across all runs (for plotting)."""
        return [r.mAP for r in self.results]
    
    def get_loss_history(self) -> list[float]:
        """Get average loss across all runs (for plotting)."""
        return [r.avg_loss for r in self.results]
    
    def get_fps_history(self) -> list[float]:
        """Get FPS across all runs (for plotting)."""
        return [r.fps for r in self.results]
    
    def get_summary(self) -> str:
        """Get a text summary of all runs."""
        if not self.results:
            return "No runs completed yet."
        
        lines = [
            f"{'Run':>4} | {'mAP':>8} | {'Loss':>8} | {'FPS':>6} | {'Duration':>8} | {'Timestamp'}",
            "-" * 70,
        ]
        for r in self.results:
            lines.append(
                f"{r.run_id:>4} | {r.mAP:>8.4f} | {r.avg_loss:>8.4f} | {r.fps:>6.1f} | "
                f"{r.duration_seconds:>7.1f}s | {r.timestamp}"
            )
        
        best = self.get_best_result()
        lines.append(f"\n🏆 Best: Run {best.run_id} (mAP: {best.mAP:.4f})")
        
        return "\n".join(lines)
