# Credit-Risk-Scoring-with-Stacked-LSTM---Credit-Card
A deep learning system that predicts the probability of a credit card customer defaulting, using 12 months of behavioural data per customer and explaining every decision with SHAP.

The Problem
Traditional credit risk models look at a single snapshot of a customer their current balance, their current bureau score and make a decision. But defaults don't happen overnight. A customer deteriorates gradually over months: their utilisation creeps up, their bureau score slides, they start taking cash advances. A snapshot model misses all of that.

The Solution
A Stacked LSTM neural network that reads 12 consecutive months of financial behaviour per customer and outputs a continuous probability of default between 0 and 1. Because it reads sequences, it can detect patterns like "utilisation rising for 6 straight months" or "payment ratio collapsing in month 9"  signals that only appear when you look at the full trajectory.

Dataset

10,000 credit card customers
120,000 rows (10,000 × 12 months) in long-format CSV
15 features per month covering credit behaviour, income, transactions, spend categories and bureau signals
6.85% real-world default rate (no artificial balancing)

