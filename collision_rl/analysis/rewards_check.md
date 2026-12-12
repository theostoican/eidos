# Expected-reward formulas vs common.py (Monte Carlo, G = 8, 40,000 groups per cell)

| distribution | reward | formula | simulated | diff |
| --- | --- | --- | --- | --- |
| concentrated errors | collision | -0.0109 | -0.0102 | +0.0007 |
| concentrated errors | csr | 0.0637 | 0.0627 | -0.0011 |
| concentrated errors | dfuser (large-G limit) | 0.3750 | 0.3730 | -0.0020 |
| spread errors | collision | 0.1261 | 0.1288 | +0.0028 |
| spread errors | csr | 0.1421 | 0.1413 | -0.0007 |
| spread errors | dfuser (large-G limit) | 0.5400 | 0.4668 | -0.0732 |
| high accuracy | collision | 0.6316 | 0.6307 | -0.0009 |
| high accuracy | csr | 0.5737 | 0.5753 | +0.0016 |
| high accuracy | dfuser (large-G limit) | 0.7250 | 0.7189 | -0.0061 |
| many unparsed | collision | 0.0778 | 0.0760 | -0.0018 |
| many unparsed | csr | 0.0900 | 0.0904 | +0.0004 |
| many unparsed | dfuser (large-G limit) | 0.3000 | 0.2922 | -0.0078 |
| no unparsed | collision | 0.1500 | 0.1511 | +0.0011 |
| no unparsed | csr | 0.1800 | 0.1803 | +0.0003 |
| no unparsed | dfuser (large-G limit) | 0.5000 | 0.4829 | -0.0171 |

Largest |diff| for collision and csr: 0.0028 (Monte Carlo s.e. per cell is about 0.0018).

## Loophole: mean reward by rollout type (simulated)

| distribution | reward | gold | wrong (parsed) | unparsed | unparsed − wrong |
| --- | --- | --- | --- | --- | --- |
| concentrated errors | collision | +1.000 | -0.477 | +0.000 | +0.477 |
| concentrated errors | csr | +0.649 | -0.202 | +0.000 | +0.202 |
| concentrated errors | dfuser | +1.000 | +0.111 | +0.000 | -0.111 |
| concentrated errors | edas (advantage) | +0.612 | -0.277 | -0.264 | +0.014 |
| spread errors | collision | +1.000 | -0.267 | +0.000 | +0.267 |
| spread errors | csr | +0.650 | -0.082 | +0.000 | +0.082 |
| spread errors | dfuser | +1.000 | +0.256 | +0.000 | -0.256 |
| spread errors | edas (advantage) | +0.613 | -0.264 | -0.261 | +0.003 |
| high accuracy | collision | +1.000 | -0.274 | +0.000 | +0.274 |
| high accuracy | csr | +0.851 | -0.085 | +0.000 | +0.085 |
| high accuracy | dfuser | +1.000 | +0.072 | +0.000 | -0.072 |
| high accuracy | edas (advantage) | +0.262 | -0.669 | -0.612 | +0.057 |
| many unparsed | collision | +1.000 | -0.383 | +0.000 | +0.383 |
| many unparsed | csr | +0.625 | -0.147 | +0.000 | +0.147 |
| many unparsed | dfuser | +1.000 | +0.096 | +0.000 | -0.096 |
| many unparsed | edas (advantage) | +0.657 | -0.236 | -0.219 | +0.017 |
