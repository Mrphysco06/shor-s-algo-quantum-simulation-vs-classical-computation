# Classical vs Quantum Integer Factorization

## Research Experiment

An experimental study comparing classical integer factorization algorithms with Shor's quantum factoring algorithm using quantum circuit simulation. The project investigates computational performance, algorithmic behaviour, and resource requirements as the input size increases.

## Overview

Integer factorization is a fundamental problem in number theory and modern cryptography. It is particularly important in the security of RSA encryption, which relies on the computational difficulty of factoring large integers.

This research explores the differences between classical and quantum approaches to integer factorization by implementing and evaluating multiple algorithms.

The experiment includes:

- **Trial Division:** A basic classical factorization approach.
- **Pollard's Rho:** A probabilistic classical factorization algorithm.
- **Shor's Algorithm:** A quantum algorithm implemented and simulated using Qiskit Aer.

The objective is to study how these approaches behave under different input sizes and experimental conditions.

## Research Objectives

1. Implement and evaluate classical integer factorization algorithms.
2. Simulate Shor's Algorithm using Qiskit.
3. Compare execution time across different input sizes.
4. Investigate computational resource requirements.
5. Examine the success rate and consistency of repeated experimental runs.
6. Understand the practical limitations of quantum circuit simulation on classical hardware.

## Technologies Used

- Python
- Qiskit
- Qiskit Aer
- NumPy
- Pandas
- Matplotlib

## Methodology

The experiment follows a comparative approach:

1. Select integer inputs for factorization.
2. Execute classical factorization algorithms.
3. Run the quantum implementation of Shor's Algorithm through a quantum circuit simulator.
4. Record execution times and relevant experimental observations.
5. Repeat experiments to investigate consistency.
6. Store experimental results in CSV files.
7. Analyse and visualize the collected data.

## Experimental Analysis

The experiment focuses on the following parameters:

- Execution time
- Input bit length
- Algorithm performance
- Repeated-run behaviour
- Quantum simulation resource requirements
- Factorization success rate

The collected data is used to understand the differences between classical algorithms and quantum algorithm simulation.

## Repository Structure

The repository contains the Python implementations, experimental datasets, and visualizations generated during the research.

- Python scripts: Algorithm implementations and experiment execution.
- CSV files: Recorded experimental results.
- Plot files: Graphical representation of experimental observations.

## Installation

Clone the repository:

```bash
git clone [https://github.com/Mrphysco06/classical-vs-quantum-factorization.git](https://github.com/Mrphysco06/shor-s-algo-quantum-simulation-vs-classical-computation
```

Install the required dependencies:

```bash
pip install qiskit qiskit-aer numpy pandas matplotlib
```

## Running the Experiment

Execute the relevant Python experiment scripts:

```bash
python filename.py
```

Replace `filename.py` with the desired experiment script.

## Research Scope and Limitations

An important distinction in this research is that Shor's Algorithm is executed using a quantum circuit simulator rather than physical quantum hardware.

Quantum circuit simulation runs on classical computing resources and can introduce significant computational overhead, particularly as circuit size increases.

Therefore, execution-time comparisons between classical algorithms and simulated Shor's Algorithm should not be interpreted as direct demonstrations of quantum computational advantage.

The experiment primarily aims to understand algorithmic behaviour, implementation characteristics, and simulation limitations.

## Conclusion

This project explores the relationship between classical and quantum approaches to integer factorization through practical implementation and experimentation.

By examining execution time, computational requirements, and algorithmic behaviour, the research aims to provide a better understanding of the potential of quantum computing in cryptographic applications and the challenges involved in simulating quantum algorithms using classical systems.

## Disclaimer

This repository is intended for academic and research purposes. The experiments are conducted in a simulated environment and should not be considered a benchmark of actual quantum hardware performance.

---

**Project Type:** Academic Research / Experimental Study

**Domain:** Quantum Computing, Cryptography, Computational Complexity

**Language:** Python
