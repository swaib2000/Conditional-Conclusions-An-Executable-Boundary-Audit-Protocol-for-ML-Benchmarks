# QUARANTINED — DO NOT INCLUDE IN PAPER

Files in this folder are reference-spec **stubs without backing evaluation
evidence**. They were written as placeholders during protocol development but
were never paired with a real forecast pull or metric evaluation.

The audit driver's "file exists ⇒ claim supported" check causes these stubs to
print as "supported" in the audit JSON, which is misleading because the
required-evidence file referenced by the claim does not actually contain a
NeuralGCM-specific evaluation. The released paper artifacts therefore exclude
these specs.

If a real NeuralGCM audit is added later, it must include:
- A real per-IC forecast pull (or reuse of a canonical public forecast set
  that genuinely contains NeuralGCM rows).
- Populated `slice_evidence` rows with metric values.
- A populated `metric_rank` JSON.

Until those pieces exist, this spec must remain quarantined.
