# Claim Inventory

## Supported Claims

- Under the current controlled real-data validation, `full` outperforms `coarse_upsample` in mean RMSE at `10%`, `25%`, `50%`, `75%`, and `100%` local scaling fractions.
- Under the same controlled validation, `full` outperforms `coarse_upsample` in mean extreme-event RMSE at `10%`, `25%`, `50%`, `75%`, and `100%`.
- Across seeds `0,1,2`, `full` has lower RMSE variance than `coarse_upsample` at all five evaluated fractions.
- The relative gain of `full` over `coarse_upsample` is strongest in the lower-data part of the scaling sweep and decreases toward `100%`.
- The repository supports a controlled evaluation framing more naturally than a new-architecture framing.
- The smoke-mode experiments validate the queue, metric, and comparison machinery.
- On the additional per-variable axis at `10%`, `seed=0`, the ordering `full < coarse_upsample` holds for both predicted variables (`u10`, `msl`), though with very different effect sizes.

## Weakly Supported Claims

- Coarse upsampling may underestimate regional gains especially for variables with sharper local structure.
  - The per-variable axis is suggestive, but it is only one fraction and one seed.
- Full regional modeling may be more stable than coarse upsampling under local data scaling.
  - Supported by lower RMSE variance at all five fractions, but the evidence still comes from a very small local subset.
- The observed gains may matter most under difficult or extreme examples.
  - Extreme-event RMSE supports this direction, but the paper should still present it cautiously.

## Unsupported Claims That Must Not Appear

- OneForecast achieves state-of-the-art performance.
- The presented results reproduce the official pretrained OneForecast model.
- The results generalize to the full released global/regional weather benchmark.
- The gains necessarily transfer to the official DGL-based stack.
- The method is novel as an architecture contribution.
- The evaluation demonstrates operational weather forecasting readiness.
- The full model improves because of physically grounded graph inductive bias.
  - That causal mechanism is not established by the current files.
- The paper provides statistically definitive evidence beyond this local controlled setup.
- The fraction sweep is equivalent to scaling over a large real benchmark corpus.
