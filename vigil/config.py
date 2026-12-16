"""Load configs/vigil.yaml into typed objects."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "vigil.yaml"


@dataclass(frozen=True)
class GearRule:
    item: str
    evidence: str | None  # body-part class that must be visible, or None
    # every_part: each visible evidence box must be covered by an item box. For gloves, one
    # bare hand is a violation even if the other hand is gloved.
    every_part: bool = False
    cover_ioa: float = 0.3  # share of an evidence box inside an item box that counts as covered


@dataclass(frozen=True)
class RulesConfig:
    open_after_s: float = 0.5
    close_after_s: float = 1.0
    lost_track_s: float = 2.0
    end_policy: str = "resolved"  # "resolved" | "last_missing"

    def __post_init__(self):
        if self.end_policy not in ("resolved", "last_missing"):
            raise ValueError(f"rules.end_policy must be 'resolved' or 'last_missing', not {self.end_policy!r}")


@dataclass(frozen=True)
class StitchConfig:
    enabled: bool = True
    max_gap_s: float = 2.0
    min_iou: float = 0.3
    max_center_dist: float = 0.5


@dataclass
class Config:
    classes: list[str]
    person_class: str
    gear: list[GearRule]
    rules: RulesConfig
    min_ioa: float
    stitch: StitchConfig = field(default_factory=StitchConfig)
    detector: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)
    vlm_baseline: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def items(self) -> list[str]:
        return [g.item for g in self.gear]


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    gear = [
        GearRule(item=name, evidence=(spec or {}).get("evidence"),
                 every_part=bool((spec or {}).get("every_part", False)),
                 cover_ioa=float((spec or {}).get("cover_ioa", 0.3)))
        for name, spec in raw["required_gear"].items()
    ]
    classes = raw["classes"]
    for g in gear:
        for name in (g.item, g.evidence):
            if name is not None and name not in classes:
                raise ValueError(f"required_gear refers to unknown class {name!r}")
    return Config(
        classes=classes,
        person_class=raw["person_class"],
        gear=gear,
        rules=RulesConfig(**raw.get("rules", {})),
        min_ioa=float(raw.get("association", {}).get("min_ioa", 0.5)),
        stitch=StitchConfig(**raw.get("tracking", {}).get("stitch", {})),
        detector=raw.get("detector", {}),
        evaluation=raw.get("evaluation", {}),
        llm=raw.get("llm", {}),
        vlm_baseline=raw.get("vlm_baseline", {}),
        raw=raw,
    )
