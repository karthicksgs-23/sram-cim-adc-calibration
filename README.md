# Charge-domain SRAM compute-in-memory: ADC calibration and weight encoding

Behavioural Monte Carlo simulator of a charge-domain SRAM compute-in-memory (CIM) macro that forms
binary-weighted sums by split charge sharing and converts them with two interleaved SAR ADCs.
It simulates chips with random circuit errors, applies digital calibration, and measures the error of
single multiply-and-accumulate (MAC) operations and the accuracy of 4-bit neural networks.

Runs on a CPU with Python and PyTorch. No circuit simulator or GPU is needed.

## What it models

- Unit-capacitor mismatch, routing parasitic at each split node, common-node parasitic
- Charge-injection offset and kT/C noise
- Gain and offset of each ADC, SAR capacitor mismatch, comparator noise

**Correction methods:** `none`, `adc_only` (gain and offset per ADC), `separate` and `joint` (estimation of
split ratios and ADC gains), and `oracle` (true chip parameters). Adding `+remap` also re-selects the stored weight codes.

**Weight encodings:** `ob` (offset binary) and `diff` (differential).

### Modelling assumptions

The architecture follows the published summary of the macro in
[doi:10.1109/TVLSI.2026.3752886](https://doi.org/10.1109/TVLSI.2026.3752886).
The points below are assumptions of this model. The parameter values are representative, not measured on silicon.

- A1: Each 4-bit weight is stored bit-sliced in four columns; a column group holds N = 64 rows.
- A2: The 4-bit input is applied as a multi-level value X/15 to every cell of a row.
- A3: Each cell stores its product on a unit capacitor, and each column shares charge across its N cells. Weights are stationary.
- A4: Bit column b contributes a fraction 2^b/8 of its cells to a common node.
- A5: Offset-binary weights store w + 8; the constant term is subtracted digitally.
- A6: Each column group has its own pair of ADCs, used alternately.
- A7: The first convolution and the classifier run digitally.

## Files

| Path | Content |
|---|---|
| `cim/hw.py` | Hardware model of one simulated chip |
| `cim/calib.py` | Calibration, reconstruction, weight encodings and remapping |
| `cim/qnn.py` | 4-bit MNIST CNN and ResNet-20 |
| `cim/nn_sim.py` | Runs a network on a simulated chip |
| `cim/data.py` | Loads MNIST and CIFAR-10 |
| `experiments/` | Scripts that write to `results/` |
| `tests/` | Unit tests |
| `results/` | Result files (CSV), training log, figures and trained models |

## Setup

Tested with Python 3.11 on Windows.

```
pip install -r requirements.txt
python -m unittest discover -s tests
```

## Run

Run all commands from the repository root.

| Command | Output in `results/` |
|---|---|
| `python experiments/mac_level.py` | `mac_methods.csv`, `mac_budget.csv`, `mac_severity.csv` |
| `python experiments/encoding.py` | `enc_methods.csv`, `enc_severity.csv` |
| `python experiments/nn_accuracy.py mnist` | `nn_mnist_default.csv` |
| `python experiments/nn_accuracy.py mnist --line-par 0.02 --tag linepar020` | `nn_mnist_linepar020.csv` |
| `python experiments/nn_accuracy.py mnist --line-par 0.02 --methods oracle,oracle+remap --tag linepar020_oracle` | `nn_mnist_linepar020_oracle.csv` |
| `python experiments/nn_accuracy.py cifar --chips 5` | `nn_cifar_default.csv` |
| `python experiments/layer_bias.py` | `layer_bias.csv` |
| `python experiments/figures.py` | `figures/*.png` |

`nn_accuracy.py` skips rows that already exist in its CSV file, so an interrupted run can be resumed.
To repeat a run from the start, give it a new `--tag`.

The trained models are included. To train them again, which overwrites the included models and takes hours for
CIFAR-10 on a laptop CPU:

```
python experiments/train.py mnist
python experiments/train.py cifar
```

Random seeds are fixed. Small differences can still occur with other library versions or processors.

## Data

MNIST and CIFAR-10 are not included. They are downloaded to `data/` on first use and remain under their own terms.

## License

MIT, see [LICENSE](LICENSE).
