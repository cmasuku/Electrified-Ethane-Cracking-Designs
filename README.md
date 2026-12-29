# Code for the Manuscript: Electrifying an Ethane Cracking Furnace at Equal Duty: Comparison of Conceptual Designs

| `code/furnace_model.py` | The design-basis model; writes `furnace_model_results.json` |
| `code/extended_analysis.py` | Sweeps and screening checks (crossover temperature and flux compatibility, parallel coils, flux profiles, radiant-source temperature, reactor heating architectures, carbon-charge break-even, electrical supply, quench integration); writes `extended_results.json` |
| `code/ert_comparison.py` | Recomputes the Electric Reaction-Tower case of Rodriguez-Gil and Agrawal (2025) on this paper's basis (Table 12) and screens the Internally Heated Cracker concept of Rodriguez-Gil and Agrawal (2024) against the selected coil (Section 3.8); writes `ert_results.json` |
| `code/literature_designs.py` | Literature benchmarks (Table 13), literature-informed refinements (Table 14: product slate, steam ratio 0.3 with a full model re-run, heating efficiency) and further designs E2, F2, H1 and P1 (Table 14, Fig. 7); writes `literature_results.json` |
| `code/coil_revision.py` | Coil revision after review: wall models (external flux and heat generated in the wall), equal-peak zoning, TMT cases and sensitivities (Table 5), Joule supply ratings (Table 6), residence time and Fig. 4 data; writes `coil_revision_results.json` |
| `code/graphical_abstract.py` | Draws the graphical abstract from the JSON files |
| `code/make_figures.py` | Draws all plotted figures from the JSON files |
| `code/requirements.txt` | Python packages needed |

## Reproducing the numbers and figures

```
cd code
pip install -r requirements.txt
python furnace_model.py          # base results
python extended_analysis.py      # sweeps (re-runs the model in-process)
python ert_comparison.py         # ERT comparison (Table 12)
python literature_designs.py     # literature benchmarks and further designs (Tables 13-15)
python coil_revision.py          # TMT cases, zoning and supply ratings (Tables 5-6, Fig. 4)
python make_figures.py           # writes ../figures
python graphical_abstract.py     # writes ../graphical_abstract.pdf/.png
```

The scripts need Python 3.10 or later and NumPy 2.0 or later (tested with NumPy 2.5, SciPy 1.18, Cantera 3.2, CoolProp 8.2). `make_figures.py` needs only numpy and matplotlib, so the figures can be redrawn from the JSON files without Cantera or CoolProp. `literature_designs.py` uses the NASA thermodynamic data file `nasa_gas.yaml` that ships with Cantera.
