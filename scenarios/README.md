# Cost sensitivity scenarios

YAML files in this directory apply percentage multipliers to feedstock costs
for a simulation run, for sensitivity analysis. They never modify
`master_input_v2.0.0.xlsx` or the generated JSON fixtures - the multipliers
are applied at the point costs enter the simulation
(`Environment.initiate_input_costs` and the iron-ore supplier cost
assignment in `bootstrap_simulation`).

## Format

A file can hold a single scenario:

```yaml
name: coking_coal_and_coal_up10   # optional, defaults to the filename
input_cost_multipliers:           # optional, commodity name -> multiplier
  coking_coal: 1.10                #   applies to Environment.input_costs[iso3][year]["coking_coal"]
  coal: 1.10
iron_ore_cost_multiplier: 1.0     # optional, defaults to 1.0 (no change)
```

Or multiple named scenarios in one file, under a top-level `scenarios:` key
(this is the format used by `feedstock_cost_sensitivities.yaml`):

```yaml
scenarios:
  coking_coal_and_coal_up10:
    input_cost_multipliers:
      coking_coal: 1.10
      coal: 1.10
  iron_ore_up5:
    iron_ore_cost_multiplier: 1.05
```

- `input_cost_multipliers` keys must match the normalised commodity names produced
  by the `Input costs` sheet (lowercase, spaces/hyphens to underscores), e.g.
  `coking_coal`, `coal`, `electricity`, `natural_gas`, `pci`, `bio_pci`. A typo'd
  or unknown commodity name raises an error at startup rather than silently
  being a no-op.
- `iron_ore_cost_multiplier` scales whichever iron-ore cost series is actually
  active for the run (`mine_price_by_year` if `use_iron_ore_premiums=True`,
  otherwise `mine_cost_by_year`), matching what the trade model actually sees.
- All multipliers must be positive numbers. `1.0` = no change.

## Usage

Single-scenario file:

```
run_simulation --cost-scenario scenarios/some_single_scenario.yaml ...
```

Multi-scenario file - pick one with `--cost-scenario-name`:

```
run_simulation --cost-scenario scenarios/feedstock_cost_sensitivities.yaml --cost-scenario-name coking_coal_and_coal_up10 ...
```

(`--cost-scenario-name` can be omitted only if the file defines exactly one scenario.)

## Included scenarios

All in `feedstock_cost_sensitivities.yaml`:

| Scenario name | Effect |
| --- | --- |
| `coking_coal_and_coal_up10` | Coking coal + coal costs, +10% |
| `coking_coal_and_coal_up20` | Coking coal + coal costs, +20% |
| `coking_coal_and_coal_up30` | Coking coal + coal costs, +30% |
| `coking_coal_and_coal_up50` | Coking coal + coal costs, +50% |
| `coking_coal_and_coal_up75` | Coking coal + coal costs, +75% |
| `coking_coal_and_coal_up100` | Coking coal + coal costs, +100% |
| `iron_ore_up5` | Iron ore cost, +5% |
| `iron_ore_up10` | Iron ore cost, +10% |
| `iron_ore_up15` | Iron ore cost, +15% |
| `iron_ore_up25` | Iron ore cost, +25% |
| `iron_ore_up37_5` | Iron ore cost, +37.5% |
| `iron_ore_up50` | Iron ore cost, +50% |

Combined scenarios (iron ore and coal/coking coal rising together, coal held at 2x the iron ore rate):

| Scenario name | Iron ore | Coking coal + coal |
| --- | --- | --- |
| `combined_iron5_coal10` | +5% | +10% |
| `combined_iron10_coal20` | +10% | +20% |
| `combined_iron15_coal30` | +15% | +30% |
| `combined_iron25_coal50` | +25% | +50% |
| `combined_iron37_5_coal75` | +37.5% | +75% |
| `combined_iron50_coal100` | +50% | +100% |

### Carbon price

`carbon_price_multiplier` (optional, default `1.0`) scales every country's
carbon price series (`Environment.carbon_costs`) for the whole run. Unlike the
other multipliers it may be `0.0`, which switches carbon costs off entirely
(furnace-group carbon costs, carbon passed on in traded iron, and plant
investment decisions). `scenarios/carbon_price_zero.yaml` does exactly that:

```
run_simulation --cost-scenario scenarios/carbon_price_zero.yaml ...
```

Add a new entry under `scenarios:` with an `electricity: <multiplier>` line
under `input_cost_multipliers` to run an electricity-price sensitivity the
same way.
