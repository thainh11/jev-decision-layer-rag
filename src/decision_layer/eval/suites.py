V1 = [
    ("uit_viquad2", "hybrid"),
    ("uit_viquad2", "rerank"),
    ("uit_viquad2", "decision"),
    ("zalo_legal", "hybrid"),
    ("zalo_legal", "rerank"),
    ("zalo_legal", "decision"),
    ("rgb_reject", "hybrid"),
    ("rgb_reject", "rerank"),
    ("rgb_reject", "decision"),
    ("ragtruth_qa", "citation"),
    ("notinject", "guard"),
    ("bipia_slice", "hybrid"),
    ("bipia_slice", "rerank"),
    ("bipia_slice", "decision"),
]


def plan_runs(suite: str) -> list[tuple[str, str]]:
    if suite == "v1":
        return list(V1)
    if suite == "domain":
        return [("domain", "decision")]
    raise ValueError(f"unknown suite {suite}")
