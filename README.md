# Blackjack Decision Model

Academic project for Information Theory (2025–2026). This Python program explores probabilistic decision-making in a simplified Blackjack model using expected rewards, recursion, memoization and Shannon entropy.

## Run

Requires Python 3.7 or later. No external packages are needed.

```bash
python Project.py
```

The script enumerates 200 combinations of player totals, visible dealer cards and usable-ace flags.

## Limitations

This is an educational mathematical model, not a complete Blackjack game. It assumes fixed card probabilities and simplified rules. Some enumerated states may not be reachable in actual play. The current information-gain function compares identical probability distributions and therefore returns zero. The original source is preserved; the mathematical model has not been fully validated.
