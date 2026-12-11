# Heathrow–Boston aviation environmental impact assessment

This project estimates the annual cruise emissions, climate impact and air-quality damage of one daily Airbus A321neo round trip between London Heathrow and Boston Logan. It compares conventional jet fuel with the sustainable aviation fuel (SAF) scenario in Imperial's AERO70042 coursework, version 3. The assessment uses 730 one-way legs and reports costs in 2024 US dollars.
Open [QAEI_Cruise_Emissions.ipynb](./QAEI_Cruise_Emissions.ipynb) for the assessment. Sections 1–11 cover the basic model. Section 12 tests whether the environmental benefits of SAF justify the extra fuel cost. The appendix contains optional tutorial checks.
## Reproduce the results

Use Python 3.12 with the packages in `requirements.txt`. In an activated environment, run the following from the directory that contains `main.py`:

```sh
python -m pip install -r requirements.txt
python main.py path/to/data
```

Replace `path/to/data` with the directory containing the three course input folders below. For example, if the inputs are in `data/` beside `main.py`, run `python main.py data`. The same script supports `python3 main.py path/to/data`.

| Course input folder | Files used for Heathrow–Boston |
|---|---|
| `Emissions/` | `ATLANTIC.nc` for the notebook's reference-inventory check |
| `GC_Output/` | `atlantic_data_v2.npz`, `base_data_v2.npz`, `c48_grid.nc4`, `Population_2015_c48.nc` |
| `QAEI_Contrails/` | `ATLANTIC_01.npz` through `ATLANTIC_12.npz` |

Use the v3 course inputs distributed for AERO70042. The repository includes the aircraft and engine inputs, cruise assumptions and Natural Earth basemap. The raw course datasets stay local.

## Results

The repository includes the [basic results](Results_Basic/numerical.dat) and [advanced results](Results_Advanced/numerical.dat) for inspection. Running the script writes both directories in the current working directory.

| Directory | Contents |
|---|---|
| `Results_Basic/` | `numerical.dat`, `impacts.json` and three BAU maps showing fuel burn, surface ozone and surface PM₂.₅ |
| `Results_Advanced/` | The corresponding Set 4 results, the same three maps and [the break-even SAF premium distribution](Results_Advanced/SAF_break_even.png) |
| `Working_Results/` | Intermediate flight, gridded fuel, composition and contrail outputs generated during a run |

## Notebook and tests

Open [QAEI_Cruise_Emissions.ipynb](QAEI_Cruise_Emissions.ipynb) in Jupyter or VS Code and select the project environment. The notebook also needs `ipykernel`. It uses `data/` beside the notebook by default. If the course files are elsewhere, set `data_dir` in the first code cell. Run the cells in order. Section 12 presents the advanced fuel comparison. The appendix holds the independent tutorial examples and checks.

With an existing Windows uv environment in `.venv`, install the notebook dependencies from PowerShell with:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt ipykernel
```

For the complete test suite, place the course inputs in `data/` at the repository root and run `python -m unittest discover -s tests -v`. The integration test uses those inputs to check the command-line output against the route results.

## Methods and sources

| Model stage | Implementation and data |
|---|---|
| Mission, fuel and emissions | `mission.py`, `emissions.py` and `fuel_grid.py` use the Tutorial 1 aircraft and engine cards, the Breguet range equation, BFFM2 for NOₓ and equivalent-flow interpolation for nvPM. Basic assumptions are recorded in `legacy_cruise_assumptions.json`. |
| Atmospheric composition | `composition.py` scales ATLANTIC minus baseline GEOS-Chem fields to annual route NOₓ using the v3 reference of 28.1 Gg/year on an NO₂ mass basis. Tutorial 2 describes the grid and mass conversions. |
| Contrails | `contrails.py` scales the signed 2019 daily energy-forcing records to the annual schedule and applies the GWP₁₀₀ conversion in Tutorials 3–4. |
| Health, climate and cost | `impacts.py` and `basic_results.py` apply the tutorial population weights, mortality relationships, US-reference VSL and social cost of carbon. The conventional fuel price uses the [EASA 2024 reference price, Table 2](https://www.easa.europa.eu/en/downloads/141675/en) and the [ECB annual USD/EUR rate](https://data.ecb.europa.eu/data/datasets/EXR/EXR.A.USD.EUR.SP00.A). |
| Advanced Set 4 | `advanced_impacts.py` estimates mortality by grid cell, weights NOₓ climate effects by emission latitude, and evaluates paired BAU/SAF draws at three discount rates. [Equations, literature and parameter sources](SET4_METHOD.md) |
