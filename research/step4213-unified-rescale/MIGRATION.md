# Call-site audit
| Site | Current implementation | Policy / unchanged part |
|---|---|---|
| LN2 shared input and MLP output | Graph rescale/configured -> Core constant_floor/virtual_output | nearest-up; one shared Q12 input for LN2/Add2 |
| Softmax shifted Score | causal_softmax/requantize -> Core constant_floor | nearest-up; additional nonpositive input range retained |
| GELU tensor input | Core constant_floor shared-bit proof | nearest-up; same quotient bit roots reused for sign |
| LN1/LN2 normalization and affine | common LayerNorm relation + Core constant_floor | instance-configured nearest-up |
| Optional Linear lower-precision mode | common Core scalar/relation | explicit legacy Floor, not used by selected natural-precision chain |
| Optional output-projection downshift | Graph rescale/floor adapter -> same Core virtual relation | explicit Floor baseline configuration retained |
| Exact upscale / identity | Graph Rescale affine claim reduction | no rounding or conversion PCS/range; producer bounds remain required |
| Bias alignment, Score /8 | existing exact scale interpretation | unchanged |
| LN mean, sqrt, inverse | existing constant-divisor, sqrt, floor-division | mathematical Floor unchanged |
| Static weight/EXP/GELU table generation | existing nearest-even quantization | unchanged |
| Reduced-model variable rounded division / old Q8 GELU | historical regression component | not a second production Block Rescale implementation |

The production Core nearest_even and Softmax rne_score implementations were
removed; exact historical source is recoverable at the archived commit.
Graph no longer implements a second virtual quotient proof: adapters delegate
to Core. Generic protocol witnesses retain the commitments/ranges needed for
binding. No bit decomposition was removed merely because observed values
were small.
