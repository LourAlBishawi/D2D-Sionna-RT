# Cellular-Constrained D2D Resource Allocation in a Synthetic 3D Scene Using Sionna RT

## Project Overview

This project investigates Device-to-Device (D2D) communication underlaying a cellular network in a synthetic three-dimensional environment.

It combines radio propagation modeling using NVIDIA Sionna RT with D2D resource allocation strategies based on the GymD2D framework.

The objective is to evaluate how different resource allocation strategies affect network throughput, interference, and cellular communication constraints.

## Objectives

- Build a synthetic 3D environment for radio propagation analysis.
- Model propagation paths using Sionna RT.
- Integrate propagation information with the D2D simulation framework.
- Evaluate cellular and D2D resource allocation strategies.
- Compare network performance across multiple topology configurations.
- Analyze interference and cellular protection constraints.

## Methodology

The project follows a cross-layer simulation approach:

1. Construct a synthetic 3D scene.
2. Generate wireless propagation information using Sionna RT.
3. Integrate propagation results into the D2D simulation environment.
4. Evaluate cellular baseline performance.
5. Apply and compare different resource allocation strategies.
6. Analyze performance across multiple topology seeds.

## Evaluated Strategies

- Cellular-only baseline.
- Random resource reuse.
- Greedy allocation with fixed transmit power.
- Greedy allocation with variable transmit power.

## Project Structure

- Article/: Research article in PDF format.
- Code/: Simulation scripts and GymD2D source code.
- Configs/: Simulation configurations and topology settings.
- Figures/: Generated scientific figures.
- Notes/: Experiment records and technical notes.
- Results/: Simulation outputs and analysis data.
- Scenes/: 3D scene meshes.
- Screenshots/: Selected simulation screenshots.

## Main Results

The following values summarize the average results across five topology configurations (seeds 43-47).

| Allocation Strategy | Network Throughput (Mbit/s) | Outage Rate | Constraint Satisfaction |
|---|---:|---:|---:|
| Cellular Only | 10.295949 | 30% | N/A |
| Random Reuse | 15.262337 | 57% | 16% |
| Greedy Fixed Power | 19.486437 | 30% | 100% |
| Greedy Variable Power | 21.836362 | 30% | 100% |

The evaluated greedy strategies achieved higher average network throughput than the compared baselines while satisfying the evaluated cellular constraints in the tested topologies.

These results are specific to the simulated configurations and do not establish global optimality.

## Technologies

- Python
- NVIDIA Sionna RT 2.2.0
- GymD2D 0.0.3
- NumPy
- Matplotlib
- Ubuntu Linux

## Reproducibility

The project includes simulation configurations, topology definitions, experiment records, generated results, and figures.

The GymD2D source code is included under Code/gym-d2d/.

Python virtual environments are excluded from version control and should be recreated using compatible package versions.

## Research Article

The complete research article is available at:

Article/D2D_Sionna_RT_Article.pdf

## Acknowledgments

This project builds upon NVIDIA Sionna RT and the GymD2D framework.

- Sionna: https://github.com/NVlabs/sionna
- GymD2D: https://github.com/davidcotton/gym-d2d
