# House price regression (NIBM workshop)

Predict the sale price of a house from its size, rooms, age and area, built as a small modular pipeline. This is a **regression** project, so it is scored with MAE, RMSE and R2.

## How to run
Open the folder that **directly contains** `main.py` in PyCharm (File > Open). If you only see another folder with the same name inside, open that inner one. Then use PyCharm's Terminal tab:

```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python main.py
```
Check: `dir` (Mac/Linux `ls`) must list `main.py` and `requirements.txt`, and `python -c "import sys; print(sys.prefix)"` must end with this project's `venv` folder.

## Pipeline
1. `src/data_preprocessing.py`  read and clean `data/raw/houses.csv`
2. `src/feature_engineering.py` encode the area column and split train/test
3. `src/train_model.py`         random forest regressor
4. `src/evaluate_model.py`      MAE, RMSE, R2
5. `src/run_inference.py`       predict `data/inference/new_houses.csv`

## Tests
```
pytest
```
