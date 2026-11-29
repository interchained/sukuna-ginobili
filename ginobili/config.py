from dataclasses import dataclass


@dataclass
class GinobiliConfig:
    """Ginobili v1 graft configuration. Defaults are the locked spec."""

    num_experts: int = 12
    top_k: int = 6
    expert_intermediate: int = 512
    full_court_k: int = 12
    # Adaptive widening is DISABLED (threshold 0) as of the run-2 spec
    # lock (Mark, 2026-11-29, option 1): training, gates, and the
    # llama.cpp runtime all serve one fixed k per token. Run 1 trained
    # with widening on (0.55) while the runtime served fixed k, a
    # train/serve skew that also made Gate 3's k comparison fictional.
    # Do not re-enable until the runtime implements widening and the
    # pack exports the threshold, so both sides read the same value.
    widen_threshold: float = 0.0
    # Routing supervision: extra probability mass placed on corpus-tagged
    # experts when building the soft target distribution (0 = no supervision,
    # 1 = hard assignment). Spec: encouragement, not dictation.
    supervision_boost: float = 0.35
    load_balance_weight: float = 0.01
    # Held-out tripwire margin (gates.heldout_tripwire): the grafted
    # model's pure lm_loss on held-out records may exceed the frozen
    # base's by at most this much before the check fails. Run 1's graft
    # sat roughly +3.5 above base on held-out-style data and no gate
    # ever compared the two, so the run "passed" while broken.
    heldout_tripwire_margin: float = 0.5
