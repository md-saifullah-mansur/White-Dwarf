# Comprehensive Documentation for figure_wd_final.py

## Purpose
The `figure_wd_final.py` script calculates mass-radius relationships for white dwarfs using Newtonian and General Relativity (GR) models. This tool aids astrophysicists in understanding the structure and evolution of white dwarfs based on theoretical models and observational data.

## Key Features
- **Physical Models**: Implements both Newtonian models and the Tolman-Oppenheimer-Volkoff (TOV) equations to derive mass and radius relationships.
- **Computational Methods**: Utilizes numerical methods for solving differential equations, ensuring accurate and efficient calculations.
- **Observational Data**: Incorporates real observational data for comparison and validation of the models.

## Outputs
The script generates the following output files:
1. `mass_radius_relation.txt`: Contains the calculated mass-radius relationship data.
2. `models_comparison.png`: A graphical comparison of Newtonian and TOV models.
3. `observational_data_summary.txt`: A summary of observational data used in the analysis.
4. `results_analysis.pdf`: A PDF report summarizing findings and interpretations.

## Physical Constants
| Constant               | Value                  |
|-----------------------|-----------------------|
| Gravitational Constant (G) | 6.67430 × 10^{-11} m³ kg⁻¹ s⁻² |
| Speed of Light (c)           | 299,792,458 m/s       |
| Proton Mass (mₚ)             | 1.6726219 × 10^{-27} kg |
| Neutron Mass (mₙ)            | 1.675 × 10^{-27} kg     |

## Key Functions
- `calculate_mass_radius()`: Calculates the mass and radius of white dwarfs based on input parameters.
- `plot_results()`: Generates plots for visualizing the mass-radius relationship.
- `read_observational_data()`: Reads and processes observational data from files.

## Usage Instructions
### Requirements
- Python 3.6 or higher
- Required libraries: `numpy`, `matplotlib`, `scipy`.

### How to Run
1. Clone the repository: `git clone https://github.com/md-saifullah-mansur/White-Dwarf`
2. Navigate to the directory: `cd White-Dwarf`
3. Install requirements: `pip install -r requirements.txt`
4. Run the script: `python figure_wd_final.py`

## Physical Interpretation
The results from `figure_wd_final.py` provide insights into the mass-radius relationships which are crucial for understanding the physical structure of white dwarfs. The differences between the Newtonian and GR models highlight how relativistic effects become significant in high-density environments, influencing the stability and evolution of these stellar remnants.